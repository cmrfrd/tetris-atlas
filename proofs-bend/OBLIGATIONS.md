# Open obligations

The goal is one online strategy that survives forever from the actual empty
board for every legal sequence of seven-piece bags, in the standard game with
no height or hole cap. The root claim is
`infinite_play_from_empty : Branches.InfinitePlay()` in
[Proofs/InfinitePlay.bend](Proofs/InfinitePlay.bend).

The [seven-piece certificate](STATUS.md#seven-piece-family-certificate)
gives a direct route from empty. In [FamilyVerifier](Proofs/FamilyVerifier.bend),
`certificate_sound` gives the root type from a single premise. The
[checker](Tetris/FamilyVerifier.bend) must return true for the supplied family
lines and strategy frames. The reader starts with `FamilyInput.empty()`.
The proof permits any initial array and count because no inventory count
can bypass the game replay or landing scan. The same premise gives
`certificate_zero` at every offset for one visible-turn policy.
The [reader proof](Proofs/FamilyReader.bend) lifts both conclusions to
the family lines and the contents of the individual strategy files.
It proves the equivalence of the notice-driven loop and the frame check.

The [native run](REFERENCE.md#run-the-verified-checker) evaluates that
premise with a compiled program. To obtain a standalone kernel theorem
we would still need a closed witness and the equality within BendTT.
The underlying [record theorem](Proofs/FamilyCertificate.bend) can also
be applied directly to `Cert.test` on decoded records. Neither route
requires another search for a Taylor recurrence.

An alternative [generated proof](REFERENCE.md#isolating-the-first-bag)
fixes the family predicate and checks every first bag. Its sole remaining
premise excludes a failed return on the representative side. This can
be attacked directly without evaluating a multi-gigabyte list in the kernel.
The same premise yields zero first-loss counts under the visible-turn rule.

[FamilyShardCover](Proofs/FamilyShardCover.bend) splits that premise into
two proofs about **the same start trie**. The [archive](REFERENCE.md#preserve-the-frozen-witness)
contains the witness from which to construct them.

1. **Winning records.** Prove `Shards.checked(~Reps.family(~Atlas.accepts), root)`
   is true. Each bucket must win seven draws from all its starts into the
   same full landing predicate. Landings may lie outside that bucket.
   [FamilyShards](Proofs/FamilyShards.bend) joins the results.
2. **Complete coverage.** For every board accepted by `Atlas.accepts`, prove
   `FamilyShardCover.contains(root, board)` is true. Either orientation
   suffices. The diagram and streams can choose opposite orientations.
   Shared diagram suffixes or matching shard counts cannot identify the
   concrete starting boards.

The kernel checked the general implication from these proofs to exclusion
of a failed representative. The [two-start example](REFERENCE.md#check-a-pair-of-starts-and-the-family-reduction)
exercises the join and both lookup orientations. The full proof must
supply both arguments for a single complete trie. A missing proof, timeout
or replay receipt cannot discharge either argument.

The original F1 and F2 concern a **specific** first-bag strategy ending
on two boards with holes. Neither is a boundary of the new family. A
targeted C search found no one-bag handoff from either of those boards
directly into the frozen family. That leaves longer handoffs undecided.
The new certificate takes its own first moves from the empty board.
It does not discharge either leaf for the original strategy.

The original series approach to the same root type uses
[`first_loss_taylor_infinite_play`](Proofs/FirstLossSeries.bend).
Its open obligation is one concrete online policy with a closed successful
domain containing the empty state, a statewise recurrence with nonzero leading
coefficient and the corresponding initial zero window. The translation from
zero counts to a finite return-bank witness is proved.
[Compiler](Proofs/FirstLossBank.bend)

The Bend opening already proves entry into the two exact states
`z_first()` and `t_first()` after the first seven draws. A sufficient
continuation obligation is one nonempty checked return tree from each
state back to either one. The two trees can use different moves and
lengths. Neither return tree has been constructed.
[Bend entry](Proofs/BagOpening.bend) · [Return obligations](Proofs/OpeningReturn.bend)

For the same Bend opening, each endpoint has exactly 2,520 surviving
first-bag orders. For a fixed continuation policy and draw offset, its
first-loss numerator after the opening is 2,520 times the sum of the
two endpoint numerators. Zero therefore requires both to vanish at that
offset. The policies at the two endpoints can be chosen independently.
What remains is to exhibit one policy for each endpoint and prove that
its counts vanish at every offset. [Opening certificate](Examples/OpeningPopulation.bend) ·
[First-loss transfer](Proofs/FirstLossOpening.bend)

One concrete obstruction now rules out extending the second-bag table
indefinitely with its default move. From either opening endpoint, two bags
in the order O, I, S, Z, T, L, J followed by O, I, S first lose on
continuation draw 17 (draw 24 from empty), before any return to empty.
Both endpoints therefore need
a continuation that covers play after the second bag. A sufficient target
is a fixed table with a positive entry into a finite refill family and a
checked positive return from every member. The [renewal proof](Proofs/FirstLossRenewal.bend)
makes all first-loss coefficients vanish for that same table. The
[losing prefix](Examples/SecondBagLoss.bend) is an explicit test for a
proposed continuation. No such closed table has been produced.

A second route allows trajectories that never return. Choose a state
predicate, prove the fixed policy survives until its first positive-time
visit from empty, and prove the same from each target. The Bend
[excursion certificate](Proofs/FirstLossExcursion.bend) then yields
infinite play. The [count partition](Proofs/FirstLossExcursionMass.bend)
applies to every draw. For an empty-board refill, both obligations
reduce to one. Prove the actual new-game policy survives until that
refill on every word, including words with no such refill. Equivalently,
prove every before-return numerator zero for this policy. The native
[renewal equation](Proofs/FirstReturnEmpty.bend) identifies these as the
only possible source of an earliest loss. The five-bag spacing constrains
the return terms. It supplies no upper bound on how long a live trajectory
can continue before returning or losing.

The finite-window reduction is also checked.
Choose a width d, establish the first d zeros from empty, and prove
that the same window implies the next zero at every state reachable
before the first return. Any losing word after the initial window
produces a concrete state violating that implication. Every safe policy
satisfies this implication for every width. A small width
and a policy satisfying the implication still need to be supplied.

A concrete proof target uses one known weight `7^(d+1)` for every board.
Show that at all reachable pre-return states the next excursion-loss count
is at most this weight times the sum of the preceding d counts. This is
equivalent to local zero extension. The multiplier bounds the total
number of possible input words at that draw. Together with the initial
zero window, the inequality suffices for survival. It remains to supply
a policy and a uniform proof of the inequality at its reachable states.
[One-sided excursion bound](Proofs/FirstLossExcursionBound.bend)
[Stopped-process cutoff](Proofs/FirstLossExcursionCutoff.bend) ·
[Coefficient equivalence](Proofs/FirstLossExcursionZeros.bend) ·
[Single-excursion reduction](Proofs/FirstLossEmptyExcursion.bend)

For the standard Lean model the existence of a finite bag recurrence for a
fixed valid stationary solver is proved. Its full reachable-board bound is
too large to justify a short numerical fit. To certify a proposed smaller
order d, one option is to prove a single d-step linear identity on every
reachable live refill board and prove the first d bag masses vanish at
empty. Another option is to bound the number of distinct conditional bag-loss
profiles. An exact zero infimum over a policy family would also imply a
surviving member, since every losing policy pays a common positive minimum
discounted cost. Establishing that infimum is a policy-specific obligation.
[Actual bag order and local certificate](Algebra/FirstLossBoundaryOrder.lean) ·
[Infimum criterion](Algebra/FirstLossBoundaryCertificate.lean)

A policy-specific alternative is to rule out all losses before the first
live return to empty at refill. The exact renewal identity then rules out
every later loss as well. Histories with no return must stay safe through
every finite prefix. The first return, when it occurs, takes a multiple
of five bags. [First-return reduction](Algebra/FirstLossExcursion.lean)

A narrower cardinality target is one phase of the refill clock. Bound
the boards reachable alive at refills r+5k by C and prove zero first-loss
mass through bag r+5C. The other four phases need no cardinality estimate.
At phase zero, C must be at least two for a winner. A legal stream with
an S last in every bag avoids all positive-time empty refills regardless
of the solver. Any phase-zero construction must protect at least one
nonempty board as well. The native [two-target identity](Proofs/FirstReturnPair.bend)
keeps the loss contribution from prefixes still outside both candidate
boards at any chosen cutoff. A proposed pair must cover those prefixes
as well as the losses before or after an actual visit. Constructing that
policy and a tractable phase bound remain open. [Empty-target obstruction](Algebra/FirstLossEmptyTarget.lean)
[Five-phase cutoff](Algebra/FirstLossPhaseCutoff.lean)

For a finite pool of refill boards, the exact reverse bag operator yields
its largest self-sustaining subfamily within one pass per initially live,
settled board. Over the full playable board universe, membership of empty
is equivalent to existence of a valid solver with zero first-loss series.
The open obligation is to establish that membership or exhibit a smaller
closed pool containing empty. The left-wall and right-wall families each
fail a last-piece test. [Refill equivalence](Algebra/FirstLossRefillCompleteness.lean) ·
[Wall exclusions](Algebra/FirstLossSkewWalls.lean)

The ten-cell shelf admits all seven last pieces. A single 24-cell board
handles all 24 orders of a final O/I/S/Z quartet. To turn this into a
full-bag obligation, cover the other remaining quartets and prove that the
preceding online moves can force the right source for every reveal. The
earliest compatible entry to the 24-cell source is draw 31, four draws
before the fifth refill. [Shelf witness](Algebra/FirstLossRefillShelf.lean)

The kernel also accepts a weaker local certificate. Fix a width `d`.
From every reachable state with zeros on draws 1 through `d`, prove zero
on draw `d+1`. Together with `d` zeros at the empty board this suffices.
A signed rational upper bound for that newest coefficient can discharge the
local implication. A losing game would provide an explicit successful prefix
to a violating state. The concrete policy and its bound remain open.
[Local cutoff](Proofs/FirstLossCutoff.bend) · [Signed rational certificate](Proofs/FirstLossRational.bend)

Board-blind placement from only the bag mask and current piece is ruled out.
On a repeated bag order that policy repeats an uneven profile, since a bag
deposits 28 cells in ten columns. A live history from empty permits at most
20 cells of cumulative difference. A candidate for the recurrence route
must vary those deposits over time on this input.
[Column ledger and drift](Proofs/FirstLossDrift.bend) · [Bag arithmetic](Algebra/FirstLossDrift.lean)

A concrete online opening establishes column balance at the first refill and
a joint hole burden of at most 15 on every prefix. Its eight upper skylines
give a finite sufficient check for hole bounds on any continuation. On draw
eight every actual refill board admits a safe move within the joint budget
that guarantees safe completion of bag two at height at most 13. A third
layout guarantees height at most 19 and balanced counts at the third refill.
Completing bag four with any of the same five layouts breaks balance for
this construction. Additional layouts now give balanced counts after bag
four and exactly equal counts after bag five. The remaining renewal
obligation is to protect the physical height and holes throughout these
bags and at reentry. The current continuation loses on draw 33 when
O,I,S,Z,T,L,J repeats. From that draw-32 board, equal counts at refill
force an immediately losing T. A different T placement survives both
possible two-piece suffixes with different final column counts. A candidate
that retains exact balance must change an earlier placement on this deal. The joint hole guard beyond draw eight remains open
across all deals. [Five-bag ledger](Algebra/FirstLossOpeningCycle.lean)

The checkerboard obstruction rules out a fixed gap budget on a single
unrevised envelope for any path with balanced five-bag checkpoints. A
sufficient replacement is to restart on every actual refill and prove the
joint gap guard at the next bag endpoint on every continuation. The proof
then covers the seven intermediate turns. A policy renewing this condition
is still missing. For a fixed plan the guard is equivalent to testing its
maximal attainable skylines. Exactly eight suffice at the initial refill.
An actual refill board must still determine the next plan through the
solver’s visible state. [Drift and endpoint renewal](Algebra/FirstLossEnvelopeDrift.lean) ·
[Exact skyline test](Algebra/FirstLossBagFrontier.lean)

Keeping a piece group exclusive to any fixed proper set of columns forever
is ruled out, even with board-adaptive placements inside the two regions.
[Column-cut obstruction](Algebra/FirstLossLaneDrift.lean) ·
[Lean opening certificate](Algebra/FirstLossBurial.lean)

[Symbolic viability](Proofs/ViabilityGame.bend) gives a sufficient
alternative to enumerating the whole winning region. Exhibit a finite
board domain, feature function and starting class IDs for which the exact
seven-draw lower fixed point contains empty. The checked reduction
`viability_game_survival` would then give `Branches.InfinitePlay()`.
[The two-board certificate](Examples/ViabilityPolicy.bend) solves only
the four-column O/I control. The standard-game certificate uses direct
replay instead of this feature-class fixed point.
[First review](STATUS.md#first-symbolic-viability-review)

## Obligation tree

The direct certificate has one outstanding premise. This is an alternative
to the opening wired into the frontier file.

```text
R7  Replay and coverage imply infinite play from empty          ✓ kernel
Z7  The same premise gives a fixed rule with zero first losses  ✓ kernel
└─ Concrete seven-draw test on a closed table and record list   ○ kernel
   ├─ All represented roots win a bag, including empty         ✓ native
   └─ All accepted landings have a root or its reflection     ✓ native
```

The [generated family proof](REFERENCE.md#isolating-the-first-bag)
provides a second route to the same root. It checks entry independently
and reduces the remaining problem to a failed return at a representative.
The two routes are alternatives. Either one would suffice.

```text
R6  Board invariant preserved for one bag implies survival     ✓ kernel
R8  Opening and no failed representative imply survival        ✓ kernel
Z8  Same premise implies zero first losses at every offset     ✓ kernel
├─ E7  Every first bag reaches the full family from empty      ✓ kernel
│  ├─ Online replies at 2,031 positions                        ✓ kernel
│  └─ All 502 landings satisfy the generated predicate         ✓ kernel
├─ A failed return would also fail on a representative        ✓ kernel
└─ No representative fails to return to the full family        ○ kernel
   ├─ Checked starts + coverage exclude failed returns         ✓ kernel
   ├─ All stored starts win into the same full predicate      ○ kernel
   │  ├─ Joined opening and one later record                  ✓ kernel
   │  └─ All 2,314,655 mirror pairs have winning records      ✓ native
   └─ Every accepted representative has a checked start        ○ kernel
      └─ Exact export and reflected coverage                  ✓ file + native
```

The final premise concerns every representative admitted by the literal
predicate. Passing the file check alone gives no moves. Winning records
alone give no proof that their starting boards cover every possible hit.
Reflection allows the exported predicate and the stream to choose
different orientations of a pair.

The original opening still has its own two leaves.

```
R  infinite_play_from_empty                                   ○ open, 2 holes
└─ R4 mirrored_chain_from_link0   link 0 and later handoffs ⇒ R   ✓ proven
   ├─ R5 mirrored_layers_play_forever   layers up to mirror ⇒ R   ✓ proven
   │  └─ R2 boundary_family_plays_forever                     ✓ proven
   │     ├─ C1 covers   set test implies list membership      ✓ proven
   │     └─ F3 entry    follows from the empty board's link   ✓ proven
   ├─ K0 link 0   the empty board hands off into layer 1      ✓ proven
   ├─ K1 link 1   layer 1 hands off into layer 2 (ready, not yet wired)   ✓ proven
   ├─ F1 later    the layers after layer 1, one per mirror pair   ○ open
   └─ F2 tail     layer 1 and each later layer hand off       ○ open
                  onto a listed board or the mirror of one

Off the path, still proven: R7 mirrored_streams_play_forever (replay,
coverage and empty entry), R6 invariant_plays_forever (no list of
boards), chain_from_link0 and
layered_family_plays_forever (the forms without the mirror), R3
closed_family_plays_forever, R1 from_renewals, E1 first_bag_entry.
Retired without proof: L1 to L4, the literal-tree leaves.
```

Each `leaf` row with status `open` is exactly one `?TODO` in the frontier
file. `make frontier-only` checks the count, and that holes appear nowhere
else. The [research-director skill](../.agents/skills/research-director/SKILL.md)
gives the rules for changing this table.

<!-- frontier-tree:begin -->
| Id | Parent | Kind | Status | Bend statement | Evidence or reason |
| --- | --- | --- | --- | --- | --- |
| R | none | root | open | `law infinite_play_from_empty: Branches.InfinitePlay()` in `Proofs/InfinitePlay.bend`, where `InfinitePlay()` is `Exists(+List<Bank.Row>, rows => Exists(R.ReturnTree, entry => @+pieces: +List<G.Piece> -> {Bank.run(pieces, rows, entry)(G.init()) == True{} : Bool}))` | Pinned by `frontier.lock`. Closed when F1 and F2 close. |
| R4 | R | reduction | proven | `law mirrored_chain_from_link0: for ~later: +List<Boards.BoardSet>, tail: {ML.handoffs(~F.every_move, ~Con{Boards.insert(Boards.empty(), G.empty()), Con{Chain.layer1(), later}}, Con{Chain.layer1(), later}) == True{} : Bool}` concludes `Branches.InfinitePlay()` | `Proofs/Chain.bend`, written by the director 2026-12-10. Combines K0 with R5. `chain_from_link0` is the same without the mirror. |
| R5 | R4 | reduction | proven | `law mirrored_layers_play_forever: for ~first: Boards.BoardSet, ~later: +List<Boards.BoardSet>, handed: {ML.handoffs(~F.every_move, ~Con{Boards.insert(first, G.empty()), later}, Con{Boards.insert(first, G.empty()), later}) == True{} : Bool}` concludes `Branches.InfinitePlay()` | `Proofs/MirrorLayers.bend`. Applies R2 to the layers' boards and their mirror images, using `wins_every_move_mirror`. |
| K0 | R4 | link | proven | `law link0: {L.handoff(~F.every_move, ~(board => Boards.has(Chain.layer1(), board)), Chain.layer0()) == True{} : Bool}` | `Proofs/ChainLink0.bend`: a 158-state, 528-edge strategy table checked by `T.check`, lifted by `closed_every_move`. Layer 1 is the two boards `[15,6,7,2,1,1,1,1,7,1]` and `[6,15,7,2,1,1,1,1,7,1]` (column masks). |
| K1 | R4 | link | proven | `law link1: {L.handoff(~F.every_move, ~(board => ML.either_side([Chain.layer2()], board)), Chain.layer1()) == True{} : Bool}` | `Proofs/ChainLink1.bend`: a 473-state, 1,438-edge strategy table. Layer 2 is ten boards of 26 cells, height 4, two holes each (`Tetris/Chain.bend`). Not yet used by the frontier: `mirrored_chain_from_link1` in `Proofs/Chain.bend` is proven and ready, and the frontier moves onto it once the layer builder shows layer 2 can be continued. |
| R3 | R | reduction | proven | `law closed_family_plays_forever: for ~cands: G.Turn -> +List<P.AtlasMove>, ~rest: Boards.BoardSet, closed: {F.closed(~cands, ~(board => Boards.has(Boards.insert(rest, G.empty()), board)), Boards.boards(Boards.insert(rest, G.empty()))) == True{} : Bool}` concludes `Branches.InfinitePlay()` | `Proofs/FamilyEntry.bend`. Off the path since the chain form; the frontier returns to it if layer 1 is ever refuted (saved as `artifacts/director/InfinitePlay.r3.bend`). |
| R6 | R | reduction | proven | `law invariant_plays_forever: for ~cands, ~inv: G.Board -> Bool, ~step: Inv.Step(~cands, ~inv), start: {inv(G.empty()) == True{} : Bool}` concludes `Branches.InfinitePlay()`, where `Inv.Step` is `@+board -> {inv(board) == True{}} -> {F.wins(~cands, ~inv, 7n, G.State{board, 0}) == True{}}` | `Proofs/Invariant.bend`. Off the path: an alternative to R4 for a described class of boards with a general closure proof. |
| R7 | R | reduction | proven | `mirrored_streams_play_forever` derives `Branches.InfinitePlay()` from `Cert.test(n, cols, U.build(U32, tree), records) == True{}`, `n == 7n` and `cols == 10n`. | [FamilyCertificate](Proofs/FamilyCertificate.bend), `make verify-family-certificate`. Off the original chain. The kernel checked the implication. Discharging its concrete replay premise is open. |
| Z7 | R7 | consequence | proven | `mirrored_streams_zero` derives zero `Words.mass` at every offset from the same replay premise. | [FamilyPolicyCertificate](Proofs/FamilyPolicyCertificate.bend), `make verify-family-certificate`. The rule consults only the boundary predicate and the visible turn. |
| R8 | R | reduction | proven | `representatives_play_forever` derives `Branches.InfinitePlay()` from entry and exclusion of `FailedRepresentative`. The generated `frozen_boundary_suffices` supplies entry for the literal predicate. | [FamilyReturn](Proofs/FamilyReturn.bend) and [FamilyRepresentative](Proofs/FamilyRepresentative.bend). The remaining premise is open in the kernel. |
| R9 | R8 | reduction | proven | `covered_representatives_return` excludes a failed representative from a checked start trie and complete coverage up to reflection. | [FamilyShardCover](Proofs/FamilyShardCover.bend). The two inputs for the full family remain open. |
| Z8 | R8 | consequence | proven | `first_loss_failed_return` traces a positive first-loss count to an admitted board with a failed one-bag return. The generated `frozen_policy_zero` needs only the premise of `frozen_boundary_suffices` at any offset. | [Fixed policy](Proofs/FamilyPolicy.bend). First-loss counts are for the same fixed selector at all horizons. |
| E7 | R8 | entry | proven | `frozen_family_opening` wins seven draws from `Game.init()` into the full predicate, using the current piece and remaining mask. | [Generation and kernel check](REFERENCE.md#isolating-the-first-bag). The proof includes the terminal membership equations. |
| R2 | R5 | reduction | proven | `law boundary_family_plays_forever: for ~cands: G.Turn -> +List<P.AtlasMove>, ~mem: G.Board -> Bool, ~boards: +List<G.Board>, ~covers: Covers(~mem, ~boards), closed: {F.closed(~cands, ~mem, boards) == True{} : Bool}, entry: {F.wins(~cands, ~mem, 7n, G.init()) == True{} : Bool}` concludes `Branches.InfinitePlay()` | `Proofs/BoundaryFamily.bend`, routine entry. |
| C1 | R2 | reduction | proven | `Family.Covers(~mem, ~boards)` for the layers and their mirror images, by `sides_cover` and `BoardLaws.has_sound` | `Proofs/MirrorLayers.bend`, `Proofs/BoardSet.bend`. |
| F1 | R4 | leaf | open | `def later() -> +List<Boards.BoardSet>` | Data: the layers after layer 1, listing one board of each mirror pair. With layer 0 (the empty board) and layer 1 they must span five cell-count residues mod 10. |
| F2 | R4 | leaf | open | `def tail() -> {ML.handoffs(~F.every_move, ~Con{Boards.insert(Boards.empty(), Game.empty()), Con{Chain.layer1(), later()}}, Con{Chain.layer1(), later()}) == True{} : Bool}` | A conjunction of one handoff per layer, each a closed `Bool` equation once `later` is given; a handoff may land on a listed board or on the mirror image of one. A link is proven with its own strategy table (about 6 ms per edge), lifted by `closed_every_move` and widened by `handoff_widen`. The whole check runs in one checker process, and memory limits it to about 200,000 to 250,000 table edges per 4-hour, 8 GiB run (measured to 108,760 edges at 8 to 11 ms each). |
| F3 | R2 | reduction | proven | `{F.wins(~cands, ~mem, 7n, G.init()) == True{} : Bool}` from `closed` and `E.Member(G.Board, G.empty(), boards)`, by `closed_member_wins`, `wins_same_draws` and `entry_from_boundary` | `Proofs/FamilyEntry.bend`. A full bag and an exhausted bag give the same seven draws. |
| R1 | R | reduction | proven | `Branches.from_renewals(+nodes, renewals: Renewals(nodes, R.Atlas{nodes}), initial: Entry(R.Atlas{nodes})) -> InfinitePlay()` | `Proofs/ReturnBranches.bend`. No longer used by the frontier; R2 is built on its `repeat_bank`. |
| E1 | R | reduction | proven | `Opening.first_bag_entry` for the two-endpoint opening | `Proofs/BagOpening.bend`, `make verify-bag-opening`. No longer used by the frontier. |
<!-- frontier-tree:end -->

### Hole moves

| Date | Move | Sound | Why easier | Not known false |
| --- | --- | --- | --- | --- |
| 2026-12-10 | Four holes (`core`, `from_z_first`, `from_t_first`, `renewals`: a state list and literal return trees) became three (F1, F2, F3). | R2 and C1 pass the routine check; the frontier reports exactly three holes. | The witness is a set of boards. The strategy inside a bag is computed by `F.wins`, so no tree is stored and the 35-placement return period no longer forces deep literals. F2 and F3 are closed decidable equations. The frontier check fell from 294 to about one CPU second because it no longer imports the first-bag opening. | The new leaves hold exactly when the root does: from any winning strategy, the boards at exhausted-bag boundaries from which the player can still play forever form such a family, and `every_move` offers every placement. This is an argument, not a checked law. |
| 2026-12-10 | Three holes (F1 family, F2 closed, F3 entry) became two (F1 `rest`, F2 closed). | R3 `closed_family_plays_forever` passes the routine check; the frontier reports exactly two holes. | One obligation fewer and nothing added: the family gains the empty board, and entry is then a consequence of closure. | Equivalent, so nothing to refute: if a closed family is entered by the new game, adding the empty board keeps it closed, since the empty board wins its bag by the entry itself. That converse is an argument, not a checked law. |
| 2026-12-10 | F1 `rest` and F2 `closed` (one family, one closure equation) became F1 `later` and F2 `tail` (the layers after layer 1 and their handoffs), with link 0 proven. | R4 `chain_from_link0` and K0 `link0` pass the routine check; the frontier reports exactly two holes. | The empty board's bag is no longer part of the open equation: it is proven in the checker. What is left is stated layer by layer, so each further link is a separate lemma. | Layer 1 could be a dead end, which would make the new leaves false. Tried: exact search (all placements, at most two holes inside the bag) finds a next-bag win for both layer-1 boards; a ten-minute native walk from layer 1 processed 2,586 descendant boards and left 479 unsolved under its limits, about the same rate as the two other first layers compared. No refutation, and no strong evidence either. If layer 1 is refuted the frontier returns to R3. |
| 2026-12-10 | F2 `tail` was weakened: a handoff may land on a listed board or on the mirror image of one (`ML.handoffs` in place of `L.handoffs`); F1 lists one board per mirror pair. | R5 `mirrored_layers_play_forever` and R4 `mirrored_chain_from_link0` pass the routine check; the frontier reports exactly two holes. | The landing test is weaker and the layers and tables are half the size. | Implied by the previous leaf (a listed board passes the either-side test), so nothing new to refute. |

### Planned breakdown of F1 and F2

F1 and F2 are one statement: a closed family exists. The user asked on
2026-12-10 for it to be broken into easier problems that workers can
prove one at a time. The split, to be made in the frontier file once the
layered law is integrated:

```
F  a closed family exists
├─ chain   link 0: the empty board hands off to layer 1        provable now
│          link 1: layer 1 hands off to layer 2                provable now
│          link n: layer n hands off to layer n+1              one lemma per link
├─ fold    the last layer hands off back into the layers       the open problem
└─ shrink  mirror halves, cheaper placements, shelf rows       structural lemmas
```

- A link is a closed statement about listed boards. A worker finds the
  strategy natively and proves the link in the checker with a strategy
  table. Each proven link is a certified survival guarantee from the new
  game for one more bag, against every order.
- The fold is where the hole stays. It is easier than F2 in one respect:
  it is about a fixed, known last layer, so it can be attacked board by
  board (merge two boards of a layer onto common end boards) and each
  such merge is again a lemma.
- A link must not commit the chain to dead boards. Before a layer enters
  the frontier, every board of it must survive several further bags in
  native search; that is the bounded refutation attempt for the move.
- The measure of progress is the number of boards in the last layer
  that do not yet fold back.

### Closed routes

| Route | Outcome | Reason |
| --- | --- | --- |
| One extra bit beyond skyline and population for every height-seven action | refuted on normalized boards | [The I and J probes](Examples/ViabilitySharp.bend) realize all four pairs of answers. |
| Predict two draws at height seven from skyline, both gap flags, row deficits, occupancy and bag | refuted even on reachable boards | [Two legal histories](Examples/ViabilityHorizon.bend) agree on all these data and disagree on survival. This leaves sufficient membership rules open. |
| Close L2 to L4 inside six rows and two holes | refuted | Each endpoint has a rank-12 loss certificate, replayed in Bend and Rust. The guarantee from empty with this opening and these caps is exactly 18 pieces. See [STATUS](STATUS.md#two-endpoints-after-the-first-bag). |
| Reorder the five opening lane groups | refuted under the same caps | All 120 layouts lose within 18 pieces; 240 further low-hole endpoint pairs also lose. |
| Height-one renewal at every bag boundary, six rows and two holes | refuted | Complete inverse and independent replay. |
| One-bag handoff from a bag boundary to the 37- or 40-class residue-zero target, six rows and two holes | refuted | The six-reveal inverse layer has no state at masks 63, 95 or 125. |
| Core made only of the two endpoints | closed for cost | Every return is a multiple of 35 placements, so each row would be a literal tree with up to 5040^5 branches. |
| A strategy that brings every order back onto layer 1 or its mirror image after leaving it (this includes the core made only of the two endpoints) | refuted, exact | `funnelback pred`: the boards that force a bag onto layer 1 or its mirror are the empty board and four boards of 20 cells; no board forces a bag onto those five. See [STATUS](STATUS.md#forcing-a-bag-onto-one-board-only-tall-boards-can-and-no-cycle-worker-1). |
| A cycle of handoffs that each end on one single board | refuted within two rows, exact; with holes, refuted through 4,998 low boards and not found from either side | No board forces a bag onto any single board within two rows (262,113 targets, any holes). On a 0.7% sample of height-3 one-hole targets and on their start boards, all 53,333 edges clear 3 to 12 rows, so none can lie on a cycle. Same STATUS section. Reopened: two of the nine single-board handoffs in the width sample clear only two rows and end on boards with holes, so handoffs that gain cells exist outside the census. Backward, 2026-12-16 (`oneback back`): of 51,106 single-board edges into 5,701 targets only 99 gain cells, none of them into a board above 69 cells; closing every board seen of at most 70 cells backward inside that range ends after six levels with no cycle. See [STATUS](STATUS.md#backward-from-boards-with-holes-single-board-handoffs-almost-always-drain-and-no-cycle-worker-1). Second backward search (`onecycle back`, 6,115 targets) agrees; both together: 92,450 edges, 100 gaining, no cycle. The exact forward list costs 20 minutes a board and was not run at scale. See [STATUS](STATUS.md#the-forward-list-of-single-end-boards-is-too-slow-a-second-backward-search-agrees-no-cycle-worker-2). |
| A proof of the 2,332,887-board family checked in parts and joined through the upstream proof cache | closed for hinted parts, measured; priced without hints | The cache joins 5,000 parts in 1.5 s, but the joining run loads every hint: general hints are 4 to 8 GB, and fixed plans, which would be 25 to 35 MB, cover 0.25% of the family (3.45% with two boards a set). Without hints the search in the checker costs upwards of 1,400 CPU-hours. A second level of joining files does not avoid the load (702 MB against 112 MB for 4.2 MB of data two imports down, everything cached), and the C search counts 178,579 placements and 22,848 family lookups a board, about 3,400 CPU-hours in the checker. Such a proof would in any case pass through the cache, not through `make frontier`. See [STATUS](STATUS.md#fixed-plans-cover-a-quarter-of-a-percent-of-the-family-worker-2). |
| A closed family inside everything this round produced, taken together: narrow gaining bags, walks from layer 1, single-board targets and all their predecessors (93,529 boards, any width) | refuted, exact: no closed subset at all | `scripts/demand-close.py`: the empty board is in no closed subset of the set; 8,041 boards die on the way, and the 504 cut searches count as alive. The last step is confirmed by `width check` on 1,412 end boards. Whether a closed subset without the empty board exists is being decided. See [STATUS](STATUS.md#the-union-of-every-board-seen-first-round-cut-work-reordered-by-demand-director). Later the same day `-R sweep` decided every board: the 93,529 boards hold no closed subset, with or without the empty board (90,046 dead with cut boards counted alive, then a full closure of the last 3,483 with no cut). |
| A small closed set collected from narrow level bags (annealed narrow strategies from clean low seeds; bands up to 60 cells, 9 rows, 6 holes) | closed for this search; each collected set exactly | `bandclose close`: five collected sets of 572 to 2,531 boards, and all 12,766 boards of the five together with the band off, have an empty largest closed subset. Narrow bags make holes (the share of boards with a narrow level bag falls from 96% at no hole to 0% at four) and end boards never coincide (0 to 0.6% reuse; siblings share none). See [STATUS](STATUS.md#narrow-level-bags-do-not-form-a-closed-set-they-make-holes-and-never-meet-worker-2). |
| Find a family by walking outward from the empty board under height ≤ 4, holes ≤ 1 until the walk closes | closed for cost | The walk expands by about 59 boards per root with 55% of frontier roots unsolved; the reachable set is in effect every low board. |
| Prune a partial walk to a closed family | closed as uninformative | Sampled first-round survival is 11% and 8%, driven by which boards the walk happened to list. The seed must be a complete universe. |
| Take every board under a low height, hole, bumpiness and cell limit as the family | closed on sampled evidence, not exactly | First-round survival at beam four is 1% to 12% across four universes of 0.3 to 4.3 million boards. |
| Shrink the end-board set of beam-found strategies while growing a family | closed, measured twice | Short runs: mean 491 to 583 end boards per root, none below 65. Long run (3,824 further roots, eight threads): members rose from 137,190 to about 793,000, still about 125 new per root; 12% of roots won from existing members and 18% died. The fast early decline came from roots next to the empty board. |
| Grow a family from fixed-placement bag plans alone | closed | About 75% of plan end boards have no valid plan of their own, at end-board limits up to height 14 and nine holes; the empty board dies at height 8, three holes. |
| Grow a family with the plan-guided search, targets tested by height ≤ 6 and holes ≤ 2 only | closed for this target test | 30% of roots die and the queue grows; the plan's end boards pass the limit but are rough. On smooth boards the same search ends on a median of 20 boards against 494. |
| Take the 2,196,407-board flat universe (height ≤ 4, holes ≤ 1, bumpiness ≤ 8, cells ≤ 28) as the family | closed at beam four, exactly | The full prune ends empty in three rounds: 78,838, then 39, then none. |
| Let the height ≤ 6, holes ≤ 2 adaptive walk run until it closes | closed for cost | 9.2 million known boards after 70,102 roots, still 87 new boards per root and 19% of roots unsolved; the decline puts closure beyond a hundred million roots. |
| Widen the beam to rescue a universe | measured, not rescued | With staged widening and an exact search for at most two holes inside a bag, first-round survival is 4.5% to 33.5% across five universes (beam four: 1% to 14%). Rising with universe size; an exact prune of a universe of millions is a multi-day run at 12 to 15 roots per second. |
| Well boards (hole-free, column nine empty, 599,511 boards) as the family, with the current search | closed for this search | 4.1% first-round survival at beam four; full width exhausts the budget on every root; 1 of 300 has a plan with hole-free end boards. Not an exact result: no search restricted to hole-free placements exists. |
| Continue the chain from layer 1 with small layers until it folds | closed for two searches; not exact | With every new board required to win its next bag, layer 2 needs 41 to 75 boards; about 80% of them then have no acceptable strategy, and each winner adds 115 to 245 boards. Nothing merges or folds within three layers. Second search, 2026-12-16 (`levelwalk`): with narrow bags of two to four end boards held inside level limits, each resolved board adds 1.8 new ones, 668 boards got stuck against 411 resolved, and the largest closed subset of every board seen (739) is empty. See [STATUS](STATUS.md#a-level-narrow-walk-from-layer-1-does-not-close-either-worker-1). |
| Build the family from the most used end boards of a grown family | closed at these sizes | Of 949 roots, none can win landing only on the top 1,000 end boards, 23 on the top 5,000 and 274 on the top 20,000 (beam-eight losses, not exact). The popular boards are the outcomes of good orders; bad orders leave tall boards that no other root shares. |
| Build the family from trees of fixed-placement plans that return to a low class | closed for plans with one partner dependency | Of about 75,000 boards visited in each of two low classes, none has a plan with every end board in the class; with a loose class 3 of 201 roots are safe for one bag and none of their leaves is. Seven pieces do not fit in separate columns, so fixed placements stack differently by order. |
| A closed family of bag-boundary boards within two rows (any holes, the real 20 rows inside the bag) | refuted, exact | `symbolic prune -H 20 -k 127 -u rows:2`: of 1,046,529 boards 16,359 win one bag back into two rows, 68 win two, none wins three. Boards within one row die in one round. See [STATUS](STATUS.md#explicit-exact-prune-over-a-listed-universe-c). |
| A closed family of hole-free bag-boundary boards with column heights up to 3 (the real 20 rows inside the bag) | refuted, exact | `symbolic prune -H 20 -k 127` on 989,527 boards: 201,929 win one bag back into the universe, 52,274 two, 2,687 three, none four. See [STATUS](STATUS.md#a-cut-for-hole-free-universes-makes-the-exact-search-14-times-faster). |
| A closed family of even boards with heights up to 2 and at most one hole (the real 20 rows inside the bag) | refuted, exact | `symbolic prune -H 20 -k 127` on 127,423 boards: 4,030 win one bag, 18 two, none three; the empty board wins none. The five six-kind games tried die there too. See [STATUS](STATUS.md#one-hole-within-two-rows-is-not-enough-for-seven-kinds-or-six). |
| A closed family of even boards with heights up to 4, bumpiness up to 8 and at most one hole (the real 20 rows inside the bag) | refuted, exact | `symbolic prune -H 20 -k 127` on 2,278,629 boards: 702,974, 206,257, 82,621, 22,642, 427, none. The empty board wins three bags in a row inside it and no more. Boards with a hole fall away first. See [STATUS](STATUS.md#one-hole-up-to-height-4-is-not-enough-empty-after-six-rounds). |
| A closed family of hole-free bag-boundary boards with column heights up to 4 that contains the empty board (the real 20 rows inside the bag) | refuted, exact | `symbolic prune -H 20 -k 127`: 8,717,049 boards of both parities give 2,044,762, 1,095,155, 688,452; the 355,254 even ones among those then give 224,891, 123,498, 44,470, 3,629, 18, none. No even board of this universe is in a closed family inside it, and only even boards follow the empty board. The empty board wins six bags in a row inside it and no more. The odd half was not finished. See [STATUS](STATUS.md#hole-free-boards-up-to-height-4-empty-after-nine-rounds). |
| A closed family of hole-free bag-boundary boards with column heights up to 5 that contains the empty board (the real 20 rows inside the bag) | refuted, exact | `symbolic prune -H 20 -k 127 -u sky:5,even` on the 25,350,275 even boards: 5,028,062, 2,977,928, 2,220,691, 1,822,411, 1,574,577, 1,403,689, 1,274,761, then a slow decline to 705,455 at round 16 and a collapse to none at round 28. The empty board wins 25 bags in a row inside it and no more. Odd boards were not run; they cannot follow the empty board. See [STATUS](STATUS.md#hole-free-boards-up-to-height-5-empty-after-28-rounds). |
| A closed seven-kind family inside the 4,628,646-board witness cut out by one simple rule | refuted for four rules, exact | The witness's boards with at least three empty columns (747,779), with steps up to 2 (454,223), with at most 24 cells (1,672,942) and with bumpiness up to 10 (923,842) each prune to nothing in 4 to 9 rounds. Bumpiness up to 12 and at least two empty columns were cut undecided. See [STATUS](STATUS.md#the-seven-kind-family-does-not-shrink-by-a-simple-rule-worker-1). |
| Proving closure of the seven-kind witness by a search computed inside the checker (no strategy literal) | closed by cost, measured | The checker evaluates about 57 million search nodes in four hours (254 µs a node); a winning board costs 13,700 nodes at the very least and 35,000 to 108,000 as measured, so one check covers 700 to 3,300 boards of the 695,343 or more that play from the empty board needs. The family as a set literal is cheap (16.7 MB, 1.5 GB). See [STATUS](STATUS.md#what-the-checker-can-evaluate-when-the-check-is-computed-worker-2). |
| A closed seven-kind family of even hole-free boards up to height 7 with every board inside a bag hole-free too | refuted, exact | `PRUNE_INHOLES=0 symbolic prune -u sky:7,even` on 395,633,287 boards: 6,914,300, 1,644,115, 376,185, 33,408, 72, none (chaotic rounds). See [STATUS](STATUS.md#play-restricted-to-hole-free-boards-does-not-close-inside-the-family-worker-1). |
| The same up to height 8 | refuted, exact | `PRUNE_INHOLES=0 symbolic prune -u sky:8,even` on 1,206,521,289 boards: 15,509,616, 4,427,920, 1,608,224, 476,834, 68,516, 422, 0 (chaotic rounds, director's run in slices). A game on ten heights alone has no closed family up to height 8. |
| A closed seven-kind family inside the witness under play that straddles no wall, for the walls 5\|5, 3\|4\|3, 4\|2\|4 or 2\|6\|2 (and any wall set containing one of them) | refuted, exact | `PRUNE_ZONES=16`, `68`, `40`, `130` on the 4,628,646 boards: empty after 5, 3, 3 and 3 rounds (worker's runs and the director's reruns). Every boundary is crossed by 12% to 15% of the moves of the unrestricted strategy. A proof from independent column zones is closed for these boards. |
| A closed seven-kind family among the smooth boards of the witness (every pair of neighbouring columns within 2, or within 3, of each other) | refuted, exact | Plain prune of the 454,223 boards within 2 (director's run, `artifacts/director/symbolic/smooth/d2`): 123,163, 16,033, 46, none after four rounds. The 1,882,333 boards within 3 (`smooth/d3`): none after nine rounds. See [STATUS](STATUS.md#shape-filters-on-the-family-do-not-leave-a-closed-part). |
| A closed family small enough to replay (about 60,000 boards for seven kinds), looked for by shape, by use and by reach | closed, measured | Shape: steps up to 2 or 3 and fewer than 20 cells end empty; steps up to 4 close on 2,332,887 boards (half). Use: `PRUNE_SHRINK` gave 62% on six kinds and on seven is too slow to decide (2,307,869 of 2,332,887 reachable from empty; first removal 1,571,313 after one round). Reach: on six kinds 96% of the family under each of three ways of picking moves. Memory: the checker holds 4 to 6 KB a replayed move. See [STATUS](STATUS.md#shape-filters-on-the-family-do-not-leave-a-closed-part). |
| A closed seven-kind family among the light boards of the witness (fewer than 20 cells) | refuted, exact | Plain prune of those 626,527 boards (director's run, `artifacts/director/symbolic/smooth/c20`): 65,327, 1,603, none after three rounds. Same STATUS section. |
| Discharge the closure of the 4,628,646-board family by replaying every record on the cheap board model in the checker | closed by cost | The replay is proven sound (`model_replay_wins`) and costs 170 µs and 13 KB a move, but the root's proof is checked in one process (a file re-checks its imports): 6.1 billion moves are about 290 CPU-hours and far beyond 8 GiB in one run. A family or a shared strategy about a hundred times smaller would fit. |
| Check one move on a set of boards at once, the sets and the strategy's parts stored as decision diagrams over the columns | closed, measured | `SHARE_DIAG=1`: the parts' diagrams have 0.76 edges per node on five kinds, 2.07 on six and about 1 on seven-kind prefixes up to 45,000 roots; other column orders, a row order and node sharing across parts change this by at most a factor of four. A hundredfold compression was needed. |
| A closed seven-kind family of hole-free boards up to height 6 with at most one hole on the board at any move inside a bag | refuted, exact | `PRUNE_INHOLES=1 symbolic prune` on the 4,628,646-board witness: 2,613,072, 1,844,952, 1,400,430, 1,064,904, 744,888, 381,258, 78,157, 1,890, none (chaotic rounds; the first three by the worker, the rest by the director from its state). See [STATUS](STATUS.md#play-restricted-to-hole-free-boards-does-not-close-inside-the-family-worker-1). |
| A closed seven-kind family of hole-free boards up to height 6 with every board inside a bag hole-free too | refuted, exact | `PRUNE_INHOLES=0 symbolic prune` on the 4,628,646-board witness (which holds every closed family of such boards): 809,977, 96,739, 631, none. The empty board loses its first bag: O, S or Z first has no winning placement. Taller hole-free boards are not covered. See [STATUS](STATUS.md#play-restricted-to-hole-free-boards-does-not-close-inside-the-family-worker-1). |
| Filling F1 and F2 with an explicit list taken from a hole-free closed family | closed by cost, measured | The smallest closed family found for six kinds has 136,697 boards and its certificate 43,466,501 edges with every state shared, against about 3 million edges for one four-hour Bend check (estimate from a 326,280-edge run). Shrinking the family failed (every sub-list tried empties). Not a refutation of F1 or F2: a small family of another shape would still do. See [STATUS](STATUS.md#a-certificate-for-a-large-family-does-not-fit-one-check-worker-1). |

Calibration, 2026-12-10: on sub-bag games with known closed families of
7 and 13 boards, the plan, plan-tree, layer and walk searches all fail to
find them. The routes above that are closed by those searches (plan-only
growth, the plan-guided search, the chain from layer 1, plan trees, and
the hub test, whose targets came from a beam search) show what those
searches cannot find, not that a small family is absent. The exact
prunes and the refutations under caps stand as stated.

The caps in the first four rows are search limits. They rule out those
witnesses, and say nothing about the standard game.

### In flight

Round 1 started on 2026-12-10 from commit eaf3dbed. Nothing here is proven
until it is integrated and the tree above changes.

| Worker | Branch | Kind | Task | Effect on the tree if it lands |
| --- | --- | --- | --- | --- |
| worker-1 | `experiment/w1-family-soundness` | reduce | Integrated as R2. | Holes moved from four to three; see the hole-move table. |
| worker-2 | `experiment/w2-family-search` | tool | Integrated: native walk, prune and independent replay. Three acceptance settings each ended UNKNOWN with the walk unclosed. | No change to the tree. See [STATUS](STATUS.md#first-search-for-a-closed-boundary-family). |
| worker-3 | `experiment/w3-board-set` | tool | Integrated. `Proofs/BoardSet.bend` proves `has_sound` for the hashed trie in `Tetris/BoardSet.bend`. | No change to the tree. A family test that runs in time proportional to the key is now available. |

Round 3 (2026-12-10, compute only): complete low universes were sampled
and look closed; see [STATUS](STATUS.md#complete-low-universes-sampled-first-round-survival).
Full prunes of the height ≤ 2 and height ≤ 3 universes are finishing
their slices as a check on the samples.

Round 4 (2026-12-10): the minimal-additions `grow` mode is integrated; it
did not concentrate strategies. See the closed routes above.

Round 5 (2026-12-10): the plan search is integrated. A planned bag ends
on two to four boards for all 300 sampled boards, against about 500 for
the beam search. This is the first evidence that a small family is
possible.

Round 6 (2026-12-10, compute only): plan-only growth is closed above.

Round 7 (2026-12-10): the plan-guided search is integrated. It
concentrates strategies on smooth boards but does not sustain a family
with a height-and-holes target test.

Round 8 (2026-12-10, compute only): the flat universe pruned to empty,
the long adaptive walk did not saturate, and the beam ladder showed the
search is not monotone in its beam. All three are closed above; see
[STATUS](STATUS.md#flat-universes-are-empty-at-beam-four-the-adaptive-walk-does-not-saturate).

Round 9 (2026-12-10): the frontier went from three holes to two (R3, F3),
strategy tables and mirror symmetry were integrated, and the long grow
run closed that route again. `make frontier` passes on commit 55e075db:
385 entries, two open leaves.

Round 10 (2026-12-10): the frontier became a chain with link 0 proven
(R4, K0), and layered families, the any-candidates lift, the staged
search and the faster table check were integrated. `make frontier`
passes on commit 0aa48f5b: 400 entries, two open leaves.

Round 11 started on 2026-12-10 from commit 0aa48f5b.

| Who | Where | Kind | Task | Effect on the tree if it lands |
| --- | --- | --- | --- | --- |
| director | `artifacts/family/g-exact` | compute | Grow a family from the empty board by minimal additions with the staged search (`w8`, at most two holes inside a bag), 3.5-hour slice on five threads. The beam-four run added about 125 boards per root with 18% of roots dying. | If the stronger search lets most roots win from existing members, growth flattens toward a closed family: a candidate for the later layers. Otherwise the route is closed for this search too. |
| director | `artifacts/family/x-f-h4k1b6c24` | compute | Exact prune (all placements, at most two holes inside a bag) of the 341,271-board flat universe, in slices on four threads. | A nonempty fixed point is a closed family; an empty one is the first exact "no" for a whole universe and placement class. |
| worker-3 | `experiment/w3-mirror-layers` | reduce | Integrated: `wins_every_move_mirror`, `mirrored_layers_play_forever`, `handoff_widen`. The director rewrote the law's body to avoid a costly conversion, added `mirrored_chain_from_link0` and rewired the frontier. | F2 weakened to landing up to mirror; see the hole-move table. |
| worker-1 | `experiment/w1-link1` | prove | Integrated: K1 `link1` into a ten-board layer 2, and `handoff_widen_side`. The director added `mirrored_chain_from_link1`. The frontier is not moved yet. | Second proven link. |
| worker-2 | `experiment/w2-fast-clear` | tool | Integrated: `fast_clear_same` for every input; a clearing edge costs about the same as a plain one. | No change to the leaf count. Later links, where most bags clear rows, stay near 6 ms per edge. |
| worker-3 | `experiment/w3-layer-builder` | tool | Integrated: the `layer` mode. From layer 1 it finds 41 to 75 boards for layer 2 when every board must win its next bag, and about four in five of those have no acceptable strategy for layer 3; winners add 115 to 245 boards each. No merges, no folds. | No change to the tree. The frontier stays after link 0; link 1 stays proven but unwired. See the closed route below. |
| worker-2 | `experiment/w2-verdict` | tool | Integrated: closed instances make nine of the ten path files pass `--verdict`; `Proofs/Chain.bend` still runs out of kernel fuel. The proven kernel costs about half a second per table edge. | No change to the tree. The gap below is narrowed to one file. |
| worker-1 | `experiment/w1-scale` | tool | Integrated: the measurement and a smaller table literal. CPU is linear at 8 to 11 ms per edge; memory limits one run to about 200,000 to 250,000 edges. | No change to the tree. The family must be ten times smaller than planned: about 60 boards with adaptive strategies, a few hundred with plans. |
| director | `artifacts/family/hub` | compute | Hub test done: of 949 roots, 0 win landing only on the 1,000 most used end boards, 23 on the top 5,000 and 274 on the top 20,000. | No change to the tree. A family built from popular boards is closed as a route at these sizes. |
| worker-3 | `experiment/w3-hub-anatomy` | tool | Integrated: analysis scripts. The most used end boards are low, smooth and hole-free, the result of bags that clear four or five rows; they take a fifth of all uses, and the rest go to tall boards that are nearly all distinct. | No change to the tree. Explains the family sizes. |
| worker-2 | `experiment/w2-proof-index` | tool | Integrated: the index lists same-file laws with their statements. | No change to the tree. |
| worker-3 | `experiment/w3-plan-trees` | tool | Integrated: the `plan-tree` mode. No board of either low class has a fixed-placement plan whose end boards all stay in the class, at any depth or width tried. | No change to the tree. Closes fixed-placement plans as a route for low classes. |
| worker-1 | read-only survey | tool | Done: the November board-family research found no closed family either and did not test our routes. Lead: a rule-graph certificate over families of boards given by predicates, with one uniform move per rule. | No change to the tree. See [STATUS](STATUS.md#earlier-board-family-research-by-the-owner-survey). |
| worker-2 | read-only survey | tool | Done: parking schedules win {O,S}, {O,S,Z}, {S,L} and any five kinds at width 10 with one boundary board per bag; in-lane hole-free play is proven lost; the gap is seven kinds into five lanes, needing straddling moves that the Lean model excluded. | No change to the tree. Lead: schedules with straddling placements, searched natively. See [STATUS](STATUS.md#earlier-strategy-and-no-go-results-by-the-owner-survey). |
| worker-3 | `experiment/w3-sub-bags` | tool | Integrated: the piece-set knob and the calibration. The finders miss the known 7-board and 13-board families of {O,S,Z} and {S,L}; the exact prune confirms every known family when seeded with it. | No change to the tree. The closed routes that rest on plan, plan-tree, layer and walk searches are uninformative about whether a small family exists. |
| worker-1 | `experiment/w1-frame` | reduce | Integrated: the frame laws, including `play_frame` and `collapse_cols`. | No change to the tree. Groundwork for family-level certificates. |
| director | `artifacts/family/x-f-h4k1b6c24` | compute | Stopped after about 200,000 of 341,271 boards of round one (about 7% surviving) to free cores; checkpoint kept. | None; the universe allows one hole and the known small families need two to six. |
| worker-1 | `experiment/w1-invariant` | reduce | Integrated as R6 `invariant_plays_forever`. | An alternative route is available; the frontier stays on the chain form. |
| worker-3 | `experiment/w3-complete-plans` | tool | Integrated: `search-c/complete.c`, calibrated: it finds the 7-board family of {O,S,Z}, a family for {S,L} and a 3-board family for five kinds, each confirmed by the exact Bend prune. In the full game the empty board has no plan with fixed moves (D ≤ 3) or with partners at D = 1. | No change to the tree. The class that can hold the known opening, partner plans with two boards per subset, is the director's run below. |
| director | `artifacts/director/complete/k127-d2-h8-p` | compute | Ended with no answer: stopped at the four-hour limit without output; the plan enumeration at two boards per subset is too slow in this tool. | None. Proves nothing. |
| director | `artifacts/director/complete/k126-d1-h8-p` | compute | Ended `TIME_CUT`: 21,059 boards expanded, 21,056 ruled out, none confirmed. | None. Proves nothing; it suggests the six-kind game without O has no family in this class. |
| worker-1 | `experiment/w1-lattice` | tool | Integrated: `search-c/lattice.c`, calibrated on the solved sub-games. From the empty board no strategy of width one exists (exhausted with no height limit beyond the game), and one of width two exists; the director proved that one in the checker. The closure at width two was cut by time. | No change to the leaf count. A closed family of the standard game has width at least two; the next step is a targeted closure at width two. |

| worker-2 | `experiment/w2-capacity` | reduce | Integrated: width certificates with `width_wins`, `width_closed`, `width_handoff`, and `link1_width` as the worked instance. Measured by the worker at 3.4 to 4.1 ms and about 17 KB per edge; one run verified 326,280 edges. | No change to the leaf count. One checker run can now verify a family of several hundred boards with width-two strategies. |
| worker-3 | `experiment/w3-family-wiring` | prove | Integrated: `scripts/gen-family-proof.py` and its regression `wiring_roots_hand_off`. In complete mode on the 13 known boards the only error is the roots equation, as it should be for a family that is not closed. The final file stays in the heavy budget up to about 45,000 to 50,000 edges. | No change to the leaf count. Once a search returns a closed family of that size, filling F1 and F2 is one generated proof. |
| worker-1 | `experiment/w1-close` | tool | Integrated: `lattice close` and `lattice target`. Calibrated on the solved sub-games. On the full game at width two nothing was decided: a step with new end boards costs as much as the unrestricted search. | No change to the tree. Folding into known boards is now a 0.04-second query; finding new end boards is the open problem. |
| director | `artifacts/director/lattice/e1-d2-h8`, `e2-d2-h8` | compute | Stopped after 80 minutes and 31 million nodes each, never past 34 of 127 subsets. | None. Whether the opening's two end boards have a width-two strategy is unknown. |
| director | `artifacts/director/lattice/c{126,123,119,111}-d1-h8` | compute | Stopped on 2026-12-11 to free cores; resumable. Width-one targeted closure on four six-kind games: each ruled out more than 350,000 boards exactly and accepted none. Not exhausted, so it proves nothing. | None. No sign of a width-one family for six kinds. |
| director | `artifacts/director/lattice/sub-e1` | compute | Done. From the opening's end board `1 7 1 0 3 1 2 7 13 7` at width two, every sub-bag of three, four or five kinds has a strategy. Of the six-kind sub-bags, 126, 123, 119 and 111 have one within 40 seconds, 125 has one after 2,078 seconds, and 63 and 95 were cut at 3,000 seconds. | None. The board is not shown dead at width two; the search is slow on {O,S,Z,T} plus two of {I,L,J}. |
| worker-1 | `experiment/w1-learn` | tool | Integrated: exact options, a lazy SAT mode and the `-N` hole restriction for `lattice root`. With `-N 1` both end boards of the width-two opening have a width-two strategy, proven by the director in the checker. The exact options did not decide the second bag. | No change to the tree. A certified two-bag chain at width two (1, 2, 4 boards); its four end boards are tall and have no strategy yet. |
| director | `artifacts/director/lattice/e1-tiers` | compute | Done: from the opening's first end board with `-N 1`, width two with every board at most 6 rows high is "none" under the restriction (24 minutes); width three at height 6 and width two with at most one hole on end boards were cut at 40 minutes. None of this proves anything. | None. |
| worker-1 | `experiment/w1-chain` | tool | Integrated: `-N` in `target` and `close`, the cleared-row requirement `-C`, tiers by cleared rows, a per-bag table. The closure accepted no new strategy; every probe for a second bag that clears two or more rows was cut or restricted. | No change to the tree. The known width-two chain clears one row per bag or fewer, against the 2.8 a family needs. |
| director | `artifacts/director/lattice/close-h8n1` | compute | Stopped by the director after about two hours of a 3.5-hour slice; resumable. Seeded closure of the full game from the empty board, width two with a width-three fallback, height limit 8, `-N 1`, eight threads: 33 queries, no strategy accepted, and three boards cut at the 400-million-node budget (the opening's first end board for a new strategy, and two third-bag boards). | None. A cut proves nothing. No width-two or width-three strategy was found for any third-bag board. |
| director | `artifacts/director/make-frontier-full-1211.log` | gate | Failed under load: 436 entries passed and two older routine entries, `Proofs/CodecRoofTraceGuarded.bend` and `Proofs/CodecRoofFullBin.bend`, exceeded the routine budget while an eight-thread search shared the machine. Each passes alone at about 16 CPU seconds of the 20 allowed. | None. Run the full gate on a quiet machine; the machine has eight fast cores and two slow ones. |
| director | `artifacts/director/make-frontier-full-1211b.log` | gate | Passed on commit 87547806 with the machine quiet: 445 entries and chain entries `ok`, then `FRONTIER OK: 2 open leaves, 2 holes, no other error`. | None; it validates the committed tree. |
| worker-1 | `experiment/w1-symbolic` | tool | Integrated: `search-c/symbolic.c`. The director's rerun of `check` agrees with explicit enumeration on all 21 configurations. Caps 2 and 3 are empty. At cap 4 the worker's run found 2,923,245 boards that win one bag, the empty board among them, before it was cut. | None yet. The tool is exact and resumable; one iteration costs hours on one thread at cap 6. |
| worker-1 | `experiment/w1-symbolic-fast` | tool | Integrated: `-j N` processes per subset size in `search-c/symbolic.c`. The director confirmed byte-identical files at cap 3 (129 files, one against four processes) and for the first iteration at cap 4, and `CHECK_OK` on all 21 configurations. Reuse of the previous iteration was measured and dropped. | None by itself. The worker projects 5 to 11 CPU-hours for the first iteration at caps 6 to 8; later iterations may cost more. |
| director | `artifacts/director/symbolic/H4` | compute | Done: `SAFE_RESULT H=4 EMPTY root=out iterations=3`. Board counts 1,095,222,947,841, then 2,923,245, then 1,343, then none. | None on the tree. Exact: no strategy keeps every board within four rows, from any board. Caps 2 to 4 are settled. |
| worker-1 | `experiment/w1-symbolic-lean` | tool | Integrated: partitioned mode `-T 1` (sets kept as parts by top-row pattern, compact resumable parts files, a resident-memory cap). The director confirmed `CHECK_OK` on both paths and that cap 4 recomputed with `-T 1` gives the known counts and result at 0.9 GiB peak. | None by itself. Cap 6 is running again inside the limits. |
| director | `artifacts/director/symbolic/H6p` | compute | Stopped. Cap 6 with `-T 1`: the first iteration finished after about 12.7 hours on one process: 11,912,188,023,871 boards win one bag within six rows, the empty board among them. The second iteration was cut for memory (7.9 GiB) in subset size one. The first-iteration set is kept (622 MB). | None. A cut proves nothing. The diagram method ends here: caps 2 to 4 are exact, caps 5 and above do not fit a second iteration. |
| director | `artifacts/director/symbolic/H8p` | compute | Stopped by the director on 2026-12-12 in subset size six of the first iteration (two of seven subsets done, two more near done, 400 to 450 million part nodes each); state deleted to recover 15 GB. | None. A cut proves nothing. The first iteration needed about 10 more hours and more disk than was free, and second iterations cost far more than first ones (measured at caps 4 and 5). Cap 8 needs a different method. |
| director | `artifacts/director/symbolic/sub` | compute | Cap 4 on sub-games, done. Exact: all seven six-kind games are `EMPTY` (5 to 8 iterations each; 63 and 119 by mirror image). The five-kind game 103 (O, I, S, L, J) ended `NONEMPTY root=in` after 29 iterations: 582,129 boards. | None on the tree. The five-kind safe set is the first nonempty one at width 10. |
| worker-1 | `experiment/w1-extract` | tool | Integrated: `export` and `extract` in `search-c/symbolic.c`. The director reran them on the five-kind safe set: 582,129 boards exported; a closed family of 796 boards and 81,235 edges extracted from the empty board; the exact Bend prune confirms it (`PRUNE_FIXED_POINT live=796 entry=WON`, kinds 103); `check` passes on both paths. | None on the tree: a five-kind game is calibration. The route from a `NONEMPTY` result to a family the checker can replay now exists and has run once end to end. |
| director | `artifacts/director/symbolic/bnd` | compute | Stopped. The full game with bag-boundary boards within 2 rows and 6 rows inside the bag (`-b 2 -H 6 -T 1`) was cut for memory in subset size four after 26 minutes; the 3-row variant was stopped by the director in size three. | None. A cut proves nothing. This shape is too heavy for the diagrams and moves to an explicit prune. |
| director | `artifacts/director/symbolic/sub/k126-H5` | compute | Stopped by the director on 2026-12-12. Six kinds without O at cap 5: 139,026,198,896 boards win one bag (29 minutes). The second iteration was cut for memory at 2.5 GiB per process; on one process with 7.5 GiB it finished five of fifteen size-two subsets in two hours, with sizes three to six to come. Work files deleted, first-iteration set kept. | None. A cut proves nothing. Second iterations at this size do not fit in the time and memory limits with the diagram method. |
| worker-1 | `experiment/w1-prune` | tool | Integrated: `symbolic prune`, the largest closed family inside a listed universe of bag-boundary boards, with any row cap inside the bag up to the real 20, on threads, resumable. The director replaced one bound (the worker's lower bound on cleared rows was not justified for boards with an empty row under a filled one) and reran the checks: five kinds at cap 4 from 933,962 boards down to exactly the symbolic safe set of 582,129; six kinds 111 as 9,497, 520, 44, 0; the 796-board family stays whole; mirror on and off and one and two threads agree; `check` passes; seven kinds at cap 4 from 2,923,245 boards gives 1,343 then none. | None by itself. It decides listed universes with the real game inside the bag. Exact by-product: no family of boards within one row is closed (seven kinds, eight rows inside the bag). |
| director | `artifacts/director/symbolic/p/rows2-H20` | compute | Done: `symbolic prune -H 20 -k 127 -u rows:2` ends `PRUNE_FIXED_POINT live=0 root=out` after three rounds (16,359, then 68, then no live boards of 1,046,529). | None on the tree. Exact: no family of bag-boundary boards within two rows is closed, with the real 20 rows inside the bag. Closed families need taller boundary boards. |
| director | `artifacts/director/symbolic/p/sky3-H20` | compute | Done: `symbolic prune -H 20 -k 127` on the 989,527 hole-free boards with column heights up to 3 ends `PRUNE_FIXED_POINT live=0 root=out` after four rounds (201,929; 52,274; 2,687; none). | None on the tree. Exact: no closed family of hole-free boards with heights up to 3, with the real 20 rows inside the bag. |
| director | `artifacts/director/symbolic/p/sky4-H20`, `p/sky3-k*` | compute | Running: the same prune on the 8,717,049 hole-free boards with heights up to 4 (seven threads, 8 GiB, four-hour slices; first round about 60 thread-hours), and the six-kind games 126, 125, 111, 123 and 95 on the height-3 universe (three threads, 45 minutes each; paused 2026-12-12 while the shared machine is short of memory, with only the game without O through its first round: 559,828 of 989,527 boards win one bag). The height-4 run finished round 1 (2,044,762 of 8,717,049 boards win one bag) and is paused there, saved, since the one-hole universe below is the better lead. The earlier queue entry (boards within three rows with holes in at most one column) is replaced by the even one-hole universes in the row below. | Exact for each universe. The six-kind runs show whether these universes are too small for seven kinds only. The pacing reading allows one worker (weekly use projected at about 100%); it is worker-1 below. |
| worker-1 | `experiment/w1-big` | tool | Integrated 2026-12-13: `prune -u sky:B[,even]` (hole-free boards as ten heights, 4 bits per index, never listed), `-e 0` (no end lists) and a 64 MiB memo cap; about 8 times less memory at the same speed, every live set unchanged. The director reran the built-in check, the height-2 six-kind run in both layouts and across nine cuts and resumes (round files byte-identical), and two sample comparisons against the older binary. Three speed ideas gained under 3% each and were dropped. | None by itself. Hole-free heights up to 5 (25,350,275 even boards) now fit in about 300 MB at about 42 thread-hours a round; heights up to 6 (111,004,537) at 150 to 450 thread-hours a round. |
| worker-1 | `experiment/w1-debt` | prove F1 by search | Integrated 2026-12-13: end-board listing and roots-only option for prune samples (rebuilt and tried by the director). Findings from samples, not rerun: holes are repaired within a bag in the late rounds; holed boards can often force a repair when rougher hole-free boards are allowed; rescuers of dying boards need rougher boards in turn, and boards at the bumpiness cap die first. | No class at which the need stops was found. Every universe so far dies from its cap inward. See [STATUS](STATUS.md#holes-are-repaired-the-need-moves-toward-rougher-boards-worker-1). |
| worker-1 | `experiment/w1-grid` | prove F1 by search | Integrated 2026-12-12: ten small even universes pruned completely, none keeps a board (at most three rounds; the empty board loses round 1 in each), and `PRUNE_ROOTS`. The director reran the longest-lived one (heights up to 3, bumpiness up to 8: 18,550, 343, none) and sampled the recommended one. Ranking from its one-bag tests: roughness, then a bottom-row hole, then height. | Recommends even boards with heights up to 5, bumpiness up to 8 and at most one bottom-row hole (2,762,657 boards; 46% and 52% win one bag in two samples), queued after the running universe. See [STATUS](STATUS.md#which-freedom-makes-boards-last-worker-1-grid). |
| worker-1 | `experiment/w1-holecut` | tool | Integrated 2026-12-12: a stronger sound cut when the live boards have holes in at most one column. The director read the proof and reran: byte-identical samples at 3.4 times less CPU on the height-4 one-hole universe and 2.5 times on height 3; the self-check build finds no winning position among 13.8 million rejected ones; the exact reference runs and a 25-round one-hole five-kind run agree with the build before. | None by itself. A round of the running one-hole universe falls from about 57 to about 17 thread-hours. |
| worker-1 | `experiment/w1-scout` | prove F1 by search | Integrated 2026-12-12: `prune -l` (round files, stop after a round) and a sample file. No seven-kind prune ended with a live board. Findings, the first three rerun by the director: cell parity never changes at a bag boundary, so only even boards matter and universes are halved; with S, Z and T in the bag hole-free families sit on boards with three odd lanes, which are odd boards, so a family that holds the empty board needs boards with a hole; allowing one hole raises one-bag survival (31% on heights up to 4 with one hole and low bumpiness). Worker's own, not rerun: all five six-kind games die on hole-free heights up to 2; the game without O on height 3 decays slowly and was cut. | Points the search at even boards with one hole. See [STATUS](STATUS.md#what-the-boards-that-survive-share-worker-1-scout). |
| director | `artifacts/director/symbolic/p/sky4-H20`, `p/sky4e-r3`, `p/h6b8r1`, `p6/sky3e-k*` | compute | Hole-free heights up to 4, seven kinds: done, empty (`p/sky4e-r3` finished the even half). Stopped, not refuted: heights up to 6 with one bottom-row hole (`p/h6b8r1`), about 125 thread-hours a round. Six-kind games on the even hole-free boards up to height 3: without O closed with 221,514 boards and without S with 287,274, the empty board in both; without I empty after 6 rounds and without T after 28; without L stopped undecided after 26 rounds (61,344 live, losing 2.5% a round) ([STATUS](STATUS.md#six-kinds-without-o-close-on-hole-free-boards-up-to-height-3)). Height 4 is empty after nine rounds (closed route above). Height 5 is empty after 28 rounds (closed route above). **Height 6 closes** (2026-12-14, `p/sky6e`, `p/sky6e-r14`): `PRUNE_FIXED_POINT live=4628646 root=in`, a closed family of 4,628,646 even hole-free boards with heights up to 6 for the seven kinds, the empty board inside; a sample of 1,500 strategies replayed with an independent engine, and a one-round prune of the whole family with the binary from before the speed work removes nothing ([STATUS](STATUS.md#a-closed-family-for-the-seven-kinds-4628646-hole-free-boards-up-to-height-6)). It is a search witness, not a Bend proof: F1 and F2 stay open. Two `close` runs with more headroom (`c/k126-sky6`, `c/k127-sky8`) were cut at 61,996 and 115,569 boards and are not resumed: no small family that way. Cut and not resumed: `close` from the empty board inside the 221,514-board six-kind family (`c/k126-fam`), 19,057 boards after 691 decided. | Exact for each universe. A live fixed point with the empty board inside is the witness for F1. |
| worker-1 | `experiment/w1-funnel` | tool | Integrated 2026-12-13: `PRUNE_SHRINK`, `symbolic funnel` and `scripts/gensky.c`. No small family: the smallest closed family with the empty board for the six-kind game without O has 136,697 boards (62% of the full 221,514; confirmed by the director with a one-round prune), and every simple sub-list tried empties or was cut undecided. A seven-kind sub-universe built the same way (69,211 boards up to height 6) is empty after three rounds (rerun by the director). See [STATUS](STATUS.md#closed-families-do-not-shrink-136697-boards-for-six-kinds-worker-1). | None. It sets the size to expect of a seven-kind family (100,000 boards or more) and so the cost of turning one into a Bend proof. |
| worker-1 | `experiment/w1-share` | tool | Integrated 2026-12-13: `symbolic share` and `search-c/verify_share_cert.py`. One certificate with shared states needs 475,283 edges for a 4,808-board five-kind family (99 a board) and 43,466,501 for the 136,697-board six-kind family (318 a board); both rebuilt and replayed by the director with the same counts. See [STATUS](STATUS.md#a-certificate-for-a-large-family-does-not-fit-one-check-worker-1). | None. It shows F1 and F2 cannot be filled from a family of this size: one four-hour check verifies about 3 million edges (estimate). |
| worker-2 | `experiment/w2-perf` | tool | Integrated 2026-12-13: 14 changes to `symbolic.c` (two new sound cuts, move hints, placement ordering, an 8 MiB memo, `PRUNE_CHAOTIC`, faster `share` and `close`). The director measured 3.67 and 3.94 times less CPU on hole-free samples, 2.34 on a one-hole sample, and 5 to 11 times less memory, with every reference result identical (round files, sample files, families, the certificate, a `-DCCCHECK` build). See [STATUS](STATUS.md#the-exact-search-is-37-times-faster-and-far-smaller-worker-2). | None by itself. Height-5 rounds take about half an hour; `-u sky:6,even` is now an estimated 40 to 120 thread-hours a round. |
| worker-1 | `experiment/w1-core` | tool | Integrated 2026-12-14: a `PRUNE_CHAOTIC` cut keeps the round's decisions, and `PRUNE_SKY=2`. No closed seven-kind family smaller than the 4,628,646-board witness was found inside it: the sub-lists with at least three empty columns, steps up to 2, at most 24 cells and bumpiness up to 10 all empty (all four rerun by the director, the first two with the same round counts); bumpiness up to 12 and at least two empty columns were cut undecided; play from the empty board reaches at least 695,343 of its boards without closing. The director measured the family as a diagram: 319,427 nodes against 836,147 for a random set. See [STATUS](STATUS.md#the-seven-kind-family-does-not-shrink-by-a-simple-rule-worker-1). | None. The witness has no small closed part of the shapes tried and no short description as a diagram. |
| worker-1 | `experiment/w1-flush` | tool | Integrated 2026-12-14: `PRUNE_INHOLES=K` (at most K holes after every placement) and a brute-force cross-check. With no hole allowed the 4,628,646-board witness prunes to nothing in four rounds and the empty board loses its first bag (both rerun by the director; the cross-check agrees on 600 roots each for K = 0 and 1). With one hole allowed the worker's prune was stopped in round 4 at 1,400,430 boards; the director continued it to the end: empty after nine rounds. See [STATUS](STATUS.md#play-restricted-to-hole-free-boards-does-not-close-inside-the-family-worker-1). | None. Play from the empty board needs holes inside a bag; a game on ten heights alone does not carry the witness. |
| director | `artifacts/director/symbolic/flush/sky8k0`, `flush/k2` | compute | Running since 2026-12-15, in resumable slices: the exact prune of the 1,206,521,289 even hole-free boards up to height 8 with no hole allowed at any move (height 7 ended empty after six rounds), and the prune of the witness with two holes allowed (one hole ended empty). Height 8 finished 03:50 EST: empty after seven rounds, so hole-free play has no closed family up to height 8 (closed route). Two holes finished 2026-12-15 11:15 EST: fixed point after 26 rounds, 2,723,174 boards, empty board in ([STATUS](STATUS.md#play-restricted-to-hole-free-boards-does-not-close-inside-the-family-worker-1)). | None by itself. A closed family of boards that stay hole-free would be a game on ten heights; it could not hold the empty board, so it would need a proven entry from it. |
| worker-2 | `experiment/w2-eval` | tool | Integrated 2026-12-14 (measurements; generators in `scripts/eval-bench/`): in the checker a `Nat` step costs 22 µs, a hole-free placement on ten heights 37 µs, a search node 254 µs; the whole 4,628,646-board family loads as one 16.7 MB literal in 1.5 GB with 164 µs a query. One 4-hour check has time for about 57 million search nodes, which is 700 to 3,300 boards. The director reran the four main numbers and got the same. See [STATUS](STATUS.md#what-the-checker-can-evaluate-when-the-check-is-computed-worker-2). | None. A computed check cannot cover a family of 695,343 boards or more: the gap is a factor of several hundred. |
| worker-3 | `experiment/w3-verify` | tool | Integrated 2026-12-15: `search-c/verify_family.c` (own pieces, drop, clear and loss code), `PRUNE_STREAM`, `scripts/verify-family-chunks.sh` and `crates/tetris-game/examples/drop_sets.rs`. The worker's full run accepts all 4,628,646 boards of the witness (12,225,095,711 moves, no board above 12 rows). The director read the verifier, reran the engine cross-check against the Rust engine on a fresh million pairs (no mismatch), the six negative controls (all rejected) and three chunks (128,646 boards, all accepted); a full rerun is in progress. See [STATUS](STATUS.md#the-seven-kind-family-verified-in-full-by-a-second-program-worker-3). | None on the Bend tree. The witness is now a closed set containing the empty board checked in full by a second, independent program against the canonical engine's rules. |
| director | `artifacts/director/symbolic/shrink/w30`, `flush/k2` | compute, decision | 2026-12-15: after enumeration by replay and the diagram form were both closed by cost, the one number that can reopen a replay proof is the size of the smallest closed seven-kind family: one check has time for about 32,000 records. Running, in resumable slices: `PRUNE_SHRINK=0.3` on the 4,628,646-board family (six kinds gave 62% this way), and the two-holes prune (2,725,726 boards after 17 rounds, still closing in on a fixed point). All three worker slots are empty by decision until one of these or the other session's work gives a task with a stated way to pay off: the pacing script projects 180% of the week's budget at one worker, and every route with a concrete plan has been measured closed. | None. A closed family near 60,000 boards would make R6 with `model_replay_wins` a matter of one check; anything near a million leaves only a proof for classes of boards. |
| director | `artifacts/director/symbolic/smooth/d2`, `flush/k2` | compute | 2026-12-15, later: the two-holes prune reached its fixed point at 2,723,174 boards after 26 rounds, empty board in; it is no smaller family. The shrink run is still inside its first full round. New bounded test of the same question from the other side, shape instead of use: of the 4,628,646 boards, 454,223 have every pair of neighbouring columns within 2 of each other (8,990 within 1; 844,615 have no column above 4; 626,527 hold fewer than 20 cells). The plain prune of the 454,223 smooth boards ended empty after four rounds (closed route). The same prune of the 626,527 boards with fewer than 20 cells also ended empty, after three rounds (closed route). The 1,882,333 boards within 3 ended empty after nine rounds. Running since 12:15 EST: the same prune of the 3,371,859 boards within 4 (`smooth/d4`, nine threads, resumable slices). At 20:13 EST: 2,333,343 boards after 21 rounds, the last round removing 102, so its fixed point is not empty and is about half the present family; resumed to the exact fixed point. It reopens nothing. Finished 01:14 EST on 2026-12-16: fixed point after 30 rounds, 2,332,887 boards, empty board in ([STATUS](STATUS.md#shape-filters-on-the-family-do-not-leave-a-closed-part)). Free disk is back near 50 GiB, so the shrink question is taken up again on this smaller closed list: `PRUNE_SHRINK=0.3` with `PRUNE_SKY=2` on its family (`symbolic/shrink/d4s30`, nine threads, resumable slices), run 01:16 to 10:05 EST and then stopped by decision, undecided: 2,307,869 of the boards are reachable from the empty board under the stored strategies, the first removal of 30% left 1,571,313 after one round, and a round costs about eight hours. Also measured: the checker holds 4 to 6 KB a move of a replay (not garbage), see the capacity table in STATUS. Pacing reads `workers=3`, projected 83%, since 10:05 EST; the slots stay empty only for want of a task with a stated payoff. Reach from the empty board on six kinds under `SHARE_STRAT=first`, `reuse` and `same` (`symbolic/reach6`): 211,785, 212,634 and 212,747 of the 221,514 boards, so preferring stored moves gives no smaller closed set. With that the search for a closed family small enough to replay is closed by measurement on every axis tried (shape, use, reach). Full `make check` on `d4b026ba`, 2026-12-16 (log `artifacts/director/gate/check-d4b026ba.log`): 512 entries passed and three (`Proofs/CodecRoofFullTrace.bend`, `CodecRoofTraceGuarded.bend`, `CodecRoofPrefixBins.bend`) hit the 20 CPU-second limit at 17 to 18 s while the machine was loaded, so that run failed and skipped the chain check. Each of the three passes when run alone (13 s, pass, 15 s), and `scripts/check-chain.sh` run alone passes (`artifacts/director/gate/chain-59016c06.log`). The gate has therefore not passed in one run since `87547806`; the three entries sit close to their limit and belong to the other session. The shrink run stays undecided and is not restarted: its state for even the 2,723,174-board two-holes family would be about 3.6 GB and is saved by writing a second copy, against 10 GiB free on a disk other sessions are filling. The shrink run was stopped inside its first round and its state deleted, undecided: free disk had fallen to 6 GiB (other sessions) while its state file stood at 4.3 GB and grew by half a gigabyte a slice, and the smooth test asks the same question at a tenth of the size. Worker slots stay empty (pacing projects 155%). | None. A closed light family would be at most a seventh of the present one; an empty fixed point closes this filter too. |
| worker-1 | `experiment/w1-funnel-back` | tool, search | Integrated 2026-12-16: `search-c/funnelback.c`, the exact set of boards that force a bag onto a target set, with a separate forward check. No cycle of single-board handoffs: none exists within two rows (complete), and every edge found elsewhere drains a tall stack by 3 to 12 rows. Nothing forces every order back onto layer 1 two bags ahead. Rerun in part by the director. See [STATUS](STATUS.md#forcing-a-bag-onto-one-board-only-tall-boards-can-and-no-cycle-worker-1). | No change to the tree. Two routes closed. |
| worker-2 | `experiment/w2-funnel-width` | tool, search | Integrated 2026-12-16: `search-c/width.c`. The empty board and both layer-1 boards have width exactly 2 (mirror images counted as one). Of 130 sampled boards, 106 have a strategy onto one or two boards and none needs more than four. The strategies found gain about 15 cells a bag and no closed set was found. Rerun in part by the director. See [STATUS](STATUS.md#most-boards-can-force-a-bag-onto-one-or-two-boards-the-strategies-found-pile-up-worker-2). | No change to the tree. Reopens the chain from layer 1: the next layer can have two boards, not 41 to 75. |
| director | none | decision | 2026-12-16: why these two tasks. Every exact family search so far required hole-free boards at the end of a bag, and there one board's bag ends on a hundred or more boards. The proven opening, which allows holes, ends on two. Forced end sets of one or a few boards with holes allowed have never been computed exactly. Worker-3 stays empty until one of the two tools reports: the natural third task (pairs and triples as targets, or growing a family from narrow boards) depends on what they find. |
| worker-1 | `experiment/w1-level-walk` | tool, search | Integrated 2026-12-16: `search-c/levelwalk.c`. The walk from layer 1 did not close: 1.8 new boards per resolved board, more boards stuck than resolved, and an empty largest closed subset in every run, layer 1 not kept. Final passes rerun by the director. See [STATUS](STATUS.md#a-level-narrow-walk-from-layer-1-does-not-close-either-worker-1). | No change to the tree. The chain from layer 1 is closed for a second search. |
| worker-2 | `experiment/w2-band-close` | tool, search | Integrated 2026-12-16: `search-c/bandclose.c`. No closed set: every collected set of narrow level bags has an empty largest closed subset, in three bands and with the band off. Narrow bags make holes and their end boards never coincide. Closure steps rerun by the director. See [STATUS](STATUS.md#narrow-level-bags-do-not-form-a-closed-set-they-make-holes-and-never-meet-worker-2). | No change to the tree. One route closed for this search; the single-board cycle route reopened for boards with holes. |
| director | none | decision | 2026-12-16, after the two integrations: narrow bags are common (width 1 to 4 on all 130 sampled boards) but the ones found gain cells, and single-board handoffs only drain. The untested combination is narrow and level: 58 of the 130 sampled witnesses already clear two rows or more on every end board. Both workers now search for families built from such bags, one rooted at layer 1 and one unrooted. Worker-3 stays empty: the remaining task is the generator that turns a found family into `later` and a checked `tail`, and it has no input until a family closes. |
| worker-2 | `experiment/w2-one-board-cycle` | tool, search | Integrated 2026-12-16: `search-c/onecycle.c`. The exact forward list of single end boards costs 20 minutes a board, so the forward rates and the exact sibling test were not done. Its own backward search on 6,115 targets finds 36 gaining edges among 69,434 and no cycle, and agrees with `oneback` on 80 sampled targets (director). See [STATUS](STATUS.md#the-forward-list-of-single-end-boards-is-too-slow-a-second-backward-search-agrees-no-cycle-worker-2). | No change to the tree. The single-board cycle route is closed as not found from either side. |
| worker-1 | `experiment/w1-one-board-back` | tool, search | Integrated 2026-12-16: `search-c/oneback.c`. Exact predecessors of 5,701 single targets, most with holes: 51,106 edges, 99 of them gaining, no cycle, longest chain five boards; the backward closure of all boards of at most 70 cells is complete. Three slices and the cycle test rerun by the director. See [STATUS](STATUS.md#backward-from-boards-with-holes-single-board-handoffs-almost-always-drain-and-no-cycle-worker-1). | No change to the tree. The single-board cycle route is closed through every low board seen. |
| director | `artifacts/director/rootclose-1217/exact`, `tools/bend-cache` in the pinned compiler | compute, decision | 2026-12-17, after the every-root run: it was cut at its limit with the 1,279 lowest roots all dead (10,544 dead boards, 504 cut ones counted alive) and is not resumed, since the remaining 92,250 roots need about 250 hours as written and the empty board is already out. Three ways to make one check hold more are closed: no large-number step (a `Nat` literal stops at 2^32), no faster evaluator in upstream 2.0.41, and import by hash needs a public publish. One thing is new: the upstream proof cache works here (link 1: 11.3 s, then 1.4 s). It could join a proof whose parts are each checked by the unmodified checker in bounded runs. It is not the gate: `make frontier` keeps the plain check, and the frontier keeps its two holes unless the plain check passes. Decision: measure whether a cached proof of the 2,332,887-board family is within reach of this machine, because no route to a plain check is open (146 CPU-hours against four) and a proof term that the plain checker would accept given time is worth more than none. Pacing reads `workers=3`; two workers are launched and the third slot is held, since the projection is 84% of the week before any worker runs. See [STATUS](STATUS.md#what-one-check-can-hold-looked-at-again-the-upstream-proof-cache-works-director). |
| worker-1 | `experiment/w1-cached-shards` | tool, measure | Integrated 2026-12-17 (`scripts/cache-scale/`, `scripts/plan-bench/`; the director reran the 50-part join and both per-board costs). The cache joins 5,000 separately checked parts in 1.5 s; parts must be checked through a wrapper beside the joining file and parallel runs need separate cache files. In the checker a fixed plan costs 0.17 to 0.20 s a board (655 edges), a general strategy 1.1 to 1.4 s (4,799 edges). General hints are closed at this scale: the joining run would load 4 to 8 GB of them. Fixed plans would need about 60 CPU-hours and 25 to 35 MB of hints for the whole family, if they cover it. Decision: worker-1's slot is held until worker-2 reports the coverage, because the next task (a soundness proof of the plan check, or a prune of the family under fixed plans only) depends on that number and pacing projects 88% of the week. See [STATUS](STATUS.md#the-cache-joins-thousands-of-parts-a-fixed-plan-costs-018-s-a-board-in-the-checker-worker-1). |
| worker-2 | `experiment/w2-plan-cover` | tool, search | Integrated 2026-12-17: `search-c/plancover.c`. Of the first 2,000 sampled boards of the 2,332,887-board family, 5 have a fixed plan that ends inside the family, 3 a strategy with one board for each set of kinds used, and 64 more a strategy with at most two (70 cut): 3.45% in all, at most 6.95%. The director's rerun of 300 boards agrees. Stopped under the brief's rule. See [STATUS](STATUS.md#fixed-plans-cover-a-quarter-of-a-percent-of-the-family-worker-2). |
| director | `artifacts/director/trans-1217` | measure, decision | 2026-12-17, evening: the watch ended after 3 h 50 min with no commit from the other session. Two points the parts route had left untested were measured and both confirm it closed: a joining file two imports above the hint data still loads all of it, and a search without hints costs about 10 s a board in the checker (3,400 CPU-hours). See [STATUS](STATUS.md#two-checks-on-the-proof-in-parts-both-confirm-it-is-closed-director). Reuse-first growth inside the family was looked up, not rerun: `symbolic share` already reaches 96% of the six-kind family under every way of picking moves. No worker is launched (the pacing script has no reading, and no task on record could move a leaf). The watch on the branch continues. | None. |
| director | `artifacts/director/rootclose-1217` (`sweep.log`, `sweep-final.log`) | compute, decision | 2026-12-17, sweep result: `ALL_OUT`, exact. The 93,529 boards hold no closed subset at all. Every listing route to the plain gate is now closed by size or by an empty search: one check replays about 5 × 10^7 strategy edges, which is a family of under about 100,000 mirror classes (20,000 with the strategies found today), against 1,166,666 for the smallest family known; the one shared table measured (five kinds) shows no saving from boards inside a bag met by several start boards, so a shared table is not expected to help. No worker is launched: no task on record could move a leaf. The full `make check` and `make frontier` passed on c6b5d5a2 in 14 minutes (`artifacts/director/gate-1217b/frontier.log`: every entry `ok`, then `FRONTIER OK: 2 open leaves, 2 holes, no other error`). The zone idea (kinds kept in column zones, one kind routed to the lower zone) was looked up before trying it: the owner decided it dead at every tested split, with the cause (one clear rate for all zones) and the exact-fit game empty up to spread 5. Held until something changes: the director watches the branch for commits from the other session and gates them. |
| director | `artifacts/director/rootclose-1217/exact`, `scripts/demand-close.py -R sweep` | compute, decision | 2026-12-17, after both integrations: the proof in parts joined through the cache is closed for hints (fixed plans cover 0.25% of the family; general hints cannot be loaded) and priced without hints at 1,400 CPU-hours or more, which is not being paid. No route to the plain gate is open: one four-hour check holds about 80,000 boards with fixed plans or 12,000 with general strategies, and the smallest closed family known has 2,332,887. No worker is launched: there is no task that could move a leaf, and pacing projects 88% of the week. Running instead, at no token cost: a sweep of the 93,529-board union, which decides whether it holds any closed subset; a closed subset of narrow strategies under 80,000 boards would be the first family that fits the plain gate. |
| director | `artifacts/director/rootclose-1217/exact` | compute, decision | 2026-12-17, result: `ROOT_OUT`, exact. The empty board is in no closed subset of the 93,529 boards. This closes the last mechanism the round had on record as a mix of data in hand. Running: the same driver with every board as a root (`-R all`), which says whether the set holds any closed subset at all; a closed subset without the empty board would be a target to steer into. No worker is launched on it: the pacing script has no reading, and no task is both ready and clearly the best next step until this ends. |
| director | `artifacts/director/rootclose-1217`, `scripts/demand-close.py` | compute, decision | 2026-12-17, later: the reordered pass below ended with an empty standing set under the recorded strategies (35,103 boards decided), which is not an answer because it never looks for a replacement strategy. Decision: ask the exact question directly. Is the empty board in a closed subset of the 93,529 boards? The driver now marks a board dead only when the exact search finds no strategy into the set minus the dead boards, searches a board again when its strategy ends on a dead board, and searches only what the empty board reaches. `symbolic close -u file:` asks the same question but did not decide the empty board in 60 s. Running, 3 h 50 min a slice, resumable. By outcome: `CLOSED` gives a closed family holding the empty board, to shrink and price against the checker; `ROOT_OUT` closes this data set, and the cut boards among the dead are searched again with a longer limit before it is called exact. |
| director | `artifacts/director/unionclose2-232230`, `scripts/demand-close.py` | compute, decision | 2026-12-17: the union closure below was cut in round 1 after 26,132 of 93,529 boards (20,483 forced into the set, 5,417 not, 232 cut; four threads, not six: the tool caps `-t`). Finishing the round in file order needs about ten more hours and says nothing until it ends. Decision: decide the same round in order of demand. Counting undecided boards as kept, 16,146 forced boards stand, the empty board among them, and they end on 4,642 undecided boards; the driver decides those first and repeats. Why: a standing set with no undecided end is a closed family by its recorded strategies, which is what `later` needs, and it is found hours earlier; the decisions are the same and stay usable by the full run. If the standing set empties, the full rounds resume from the same directory. Worker slots stay empty until this answers: both next tasks are chosen by it. See [STATUS](STATUS.md#the-union-of-every-board-seen-first-round-cut-work-reordered-by-demand-director). |
| director | `artifacts/director/unionclose2-232230` | compute, decision | 2026-12-16, after the two backward integrations. Running: the exact largest closed subset (`bandclose close`, band off, six threads, resumable, at most 3 h 50 min a slice) of all 93,529 boards seen by this round together: the collected narrow sets, the walks from layer 1, every backward target and every predecessor of both backward searches, the empty board and layer 1. The earlier closures took each search alone; none mixed the narrow gaining bags with the tall boards that drain onto one board, and the drains are the only place where end boards were seen to coincide (40 to 90 boards force onto one). A first run on 62,914 of these boards was stopped after 5,939 decisions to restart on the larger set. All worker slots are empty this turn: the forward list of single end boards is too slow to scale, the cycle route is closed from both sides, and every task now on the list depends on what survives this closure. The pacing script reads two workers with the week projected at 95%. Next tasks, by outcome: a non-empty closed subset goes to a worker to shrink, verify and connect to layer 1, and then to the width-certificate generator; an empty one leaves steering low boards into the drain starts over two bags as the one untested mechanism. Recorded for that choice: the checker evaluates a `U32` bit by bit and a small `Nat` step in about 20 µs ([STATUS](STATUS.md#what-the-checker-can-evaluate-when-the-check-is-computed-worker-2)), so packing boards into machine words cannot make a replay of the 2,314,655-record family fit one check; only a small family or an argument that does not list boards can. |
| director | none | decision | 2026-12-16, after worker-2's integration: chance never makes end boards coincide, so the next search builds coincidence in. A cycle of single-board handoffs is the smallest possible closed family, and the two kinds of edge it needs are both on record: handoffs that gain 8 cells (two of nine in the width sample, onto boards with holes) and handoffs that drain. The census that found no cycle looked only at clean low targets. Worker-3 stays empty. The task first written here for it, proving a link from layer 1 through a generator, already exists: K1 `link1` is proven from a width certificate written by `scripts/gen-width-cert.py`, and `scripts/gen-family-proof.py` wires a family. So the proof step for a small family is ready and still has no input. |
| worker-1 | `experiment/w1-diagrams` | tool | Integrated 2026-12-15: `SHARE_DIAG=1` builds exact decision diagrams of a shared strategy's board sets and of its parts per (kind, move). Edges per part node: 0.76 on the five-kind family, 2.07 on the six-kind family, 0.55 to 1.18 on prefixes of the seven-kind family (director reran five kinds and a 5,000-root prefix). | None. It closes the set-at-once route with column diagrams: about one edge per node where about a hundred is needed. |
| worker-1 | `experiment/w1-replay` | prove | Integrated 2026-12-15: `model_play_good` (`Proofs/ModelGood.bend`) and `model_replay_wins` (`Proofs/ModelReplay.bend`): a checked model replay of a record on a good root gives `F.wins(~F.every_move, ~inv, 7n, G.State{M.decode(root), 0})`. `record0_wins` proves the empty board's bag this way in 6.4 CPU seconds. Ordinary checker only; `--verdict` runs out of CPU or rejects the `~` hypothesis. | None yet. It is the per-board premise of R6. One checker process holds about 230 records in 8 GiB and at most about 32,000 in 4 hours (director's measurement: 170 µs and 13 KB a move), against 2,314,655 in the family, and a file re-checks its imports, so replaying the whole family is closed by cost. |
| worker-1 | `experiment/w1-bridge3` | prove | Integrated 2026-12-15: `model_play_same` and `model_play_same_holds : PM.ModelPlaySame()` (`Proofs/ModelPlaySame.bend`): on a normal model board every move decodes to the `G.play` outcome, clears included. Ordinary checker only; `--verdict` ran out of CPU. `model_play_normal` as briefed is false: `Examples/ModelNormalGap.bend` shows a normal board whose successor is not normal, because `M.normal` reads the row list only up to row 23. | None yet. The bridge half of a kernel replay is done; the kept invariant (normal and at most 24 row entries) and the law from `MR.wins` to `F.wins` remain. |
| worker-1 | `experiment/w1-bridge2` | prove | Integrated 2026-12-15, partial: `model_play_dry` (`Proofs/ModelBridge.bend`) is `ModelPlaySame` for every move that clears no row, with the landing, window, full-row and top-out laws behind it (nine new files, all passing the routine check). Open: moves that clear a row, and that play keeps a board normal. | None yet. |
| worker-1 | `experiment/w1-bridge` | prove | Integrated 2026-12-15, partial: column facts of the bridge are proven (`model_word_bits`, `model_height_same`, `model_dist_same`, `model_put_same`, `clear_bit`, `model_clear_same`, `clear_columns`, `clear_count`, `model_lost_same`; five new files under `Proofs/Model*.bend`, each passing the routine check). `model_play_same` itself is not proven: the window minimum of the landing, invalid moves, full rows, the loss shortcut without a clear, kept normality and the assembly are open. | None yet. |
| worker-1 | `experiment/w1-model` | tool | Integrated 2026-12-15: `Tetris/Model.bend` (unary column heights and hole rows), `Tetris/ModelReplay.bend`, `scripts/model-bench/`, `search-c/model_trace.c`. A guided replay of real records costs 261 to 271 CPU µs a move in the checker (265 in the director's rerun on other records), against 1,400 for `Fast.play` and 7,800 for `G.play`. The model agrees with `G.play` on 243 million native pairs (18.4 million in the director's rerun). The bridge `ModelPlaySame` in `Proofs/Model.bend` is stated, not proven. | None yet. It prices the kernel replay of the whole family at about 400 CPU-hours (estimate), which makes R6 or R8 with a sharded replay a possible route once the bridge and the replay soundness law are proven. |
| worker-1 | `experiment/w1-zones` | tool | Integrated 2026-12-15: `PRUNE_ZONES=MASK` (no placement may straddle a chosen column boundary). On the witness the fixed point is empty for 5\|5, 3\|4\|3, 4\|2\|4 and 2\|6\|2, all rerun by the director; 2\|8, 3\|7 and 4\|6 not decided. | None. It closes the route of a family built from independent column zones for hole-free boards up to height 6. |
| worker-2 | `experiment/w2-rules` | tool | Integrated 2026-12-14: `SHARE_RULE`, `SHARE_POSFREE`, `SHARE_SAVE`. On the seven-kind witness a shared certificate reaches 102.6 million edges at 82,000 roots and still grows by about 900 a root; six position signatures were tried as rule tables and none both stops growing and has few conflicts (fine ones: one signature per edge; coarse ones: about half the moves are exceptions). One rule run and the plain count rerun by the director with the same numbers. See [STATUS](STATUS.md#winning-play-on-the-seven-kind-family-is-not-a-small-rule-table-worker-2). | None. It closes these six descriptions as rule tables; the moves measured were the first winning ones found, not moves chosen to be regular. |
| worker-1 | `experiment/w1-fast` | tool | Integrated 2026-12-12: the one-bag search of `symbolic prune` is 2.3 times faster on hole-free universes and 1.6 times within two rows, with identical decisions (bit-sliced cut, incremental placements, refuting kind first). The director read the diff and reran the self-check build, three samples against the build before, the exact reference runs and the full height-3 run (same four round counts, 27 minutes on seven threads). Short of the five-fold target; the worker stopped at its call budget. | None by itself. A first round at height 4 falls from about 40 to about 15 thread-hours; height 5 (50.7 million boards) is about 85 thread-hours a round, and boards within three rows (10^9) stay out of reach. |
| worker-1 | `experiment/w1-lazy` | tool | Integrated: `symbolic close`, an exact closure directed from the start board inside a predicate universe (`rows:B`, `sky:B`, `holes:K`, `cells:C`, `file:PATH`). The director read the death rule in the diff and reran: five kinds at cap 4 within four rows closes with 390 boards and 42,669 edges, with no safe set given, and both prunes confirm it; seven kinds within one and two rows end `CLOSE_ROOT_OUT`, as the prune says; `check` passes. Not reproduced: the root-out answers for 127 and 111 at cap 4 (the worker's runs were cut at 42 minutes). | None by itself. On the standard game the family grows about a hundred times faster than it is decided (worker's 170-second cuts), so long runs are needed to learn anything. |
| director | `artifacts/director/symbolic/H6`, `H7`, `H8` | compute | Stopped inside the first iteration, resumable: cap 6 at subset size six, caps 7 and 8 at size five. Single results reach 34 to 40 million nodes; the runs passed the 8 GiB limit in resident memory and had written 18 GB of state with 16 GiB of disk left. | None. A cut proves nothing. Caps 6 to 8 need a solver that works within 8 GiB and a few GB of disk. |
| director | `search-c/symbolic.c`, `artifacts/director/symbolic/H8b4` | tool, compute | Added `-b ROWS` (bag-boundary boards below a low row, boards inside a bag up to the cap), checked against explicit enumeration on 11 small configurations. The run with boundary rows 4 under cap 8 was stopped at 8.2 GiB in subset size three, with results up to 22 million nodes. | None. The restriction makes the early sets heavier, not lighter. |

Assessment, 2026-12-11 (director's judgement, not a result). The narrow
route is drying up: width one is impossible, and the width-two chain
clears one row per bag or fewer where 2.8 are needed. Adaptive strategies
clear rows but spread over many end boards (the owner's Rust chain grew
2, 14, 83, 1000+; ours 2, 10, 41 to 75). The checker can verify about
470,000 edges in one run, a few hundred boards. No search so far has
produced a closed family of that size, and none has shown that one
cannot exist. One worker runs at a time on the pacing reading (weekly use above
the sustainable rate).

Direction change, 2026-12-11. The seeded closure added nothing, so the
width-bounded search is parked. Every enumerative route has failed on
size, never on a death, and each one sampled a universe it could not
complete. The next tool is symbolic: an exact fixed point over all
boards under a row cap, held as decision diagrams. It can fail by
blowing up in memory; if it does not, it answers a question none of the
closed routes could.

The owner asked on 2026-12-10 for proof work to run beside the searches.
The pacing script allowed one worker at that time; workers 2 and 3 were
started on the owner's request. Workers 2 and 3 are held empty on the
pacing script's reading (one worker). Ready queue: the proof generator on
width certificates; a law that a played successor is valid, to drop the
per-node validity test; `--verdict` for
`Proofs/Chain.bend`; closures for the six-kind games 123, 119 and 111;
the order anatomy of bad bags.

Not ours: `Proofs/FirstLossSeries.bend` in the integration checkout belongs
to a separate agent working independently on another research direction
(owner's note, 2026-12-10). The director and workers do not edit, stage or
commit it, and integration commits name their files explicitly. If it
ever holds a `?` hole, `make frontier-only` will fail on it, because the
gate allows holes only in the frontier file; that would be reported, not
worked around.

Known gap, not on the goal's path: `--verdict` passes on every reduction
file except `Proofs/Chain.bend`, which runs out of the proven kernel's
fuel comparing two closure terms. At about half a second per table edge
the proven kernel could not validate a root built on millions of edges
in any case. `make check` and `make frontier` use the ordinary check.

The intended direction: reduce the root to a single decidable statement
about a finite board family, find the family by native search without
caps on the game, then shrink the family or the check until the ordinary
checker can evaluate it.

## Supporting obligations

The remaining rows record open work that supports the tree or stands beside
it. See the [checked status](STATUS.md).

| Claim | Completion criterion |
| --- | --- |
| Closed safe family | Exhibit a nonempty complete-state family with a legal response after every available current piece, such that every exact successor remains inside the family. Verify bag consumption and refill. |
| 35-turn policy cycle | The exact elimination and cyclic handoff theorems check. Prove coverage of a practical phase-zero catalog and run exact elimination with complete handoff evidence. For a positive result, verify entry from the actual empty board. |
| Six-row, two-hole horizon | Decide the exact 35-placement query from empty. The capped searches are unknown. The rank-11 certificate is for the four-row control. |
| Ranked recovery | Build a recovery certificate into a concrete core, check positive-length renewed return from that core, and prove entry from empty. |
| Solver pruning | The reduced catalog, finite bound comparison, and simulation transfer laws check. Fixed-suffix refutation is sound but missed all 17 S-first rivals on the tested suffix. Find effective suffixes or stronger reusable bounds. |
| First-loss series | Bend proves the numerator counts distinct first-failing words and proves legal-prefix denominators for every valid mask. Lean proves cylinder masses and finite feature bounds. Supply a compact invariant feature family and the initial zero coefficients for one legal online policy. |
| Bag-boundary compression | Equal skylines share the landed sprite, and independent column options admit exact linear-time row tests and common-mask updates. Six four-board families share one bag but fail the common two-bag search. Find a compact family invariant that survives clears and refills, or a simulation that lets concrete variants use different replies. |
| Residue-8 to residue-6 handoff | The exact inverse rules out the fixed historical anchors. The archived O/I/S/Z/T supports are pairwise disjoint after L and J, and checked gap transport gives a local obstruction. Derive a reusable shape classification for the disjoint supports and apply it to other targets. |
| Compact value certificate | Exhibit a pure score of the exact visible turn and a positive threshold. Prove the actual init admits every first draw and that one deterministic successful placement at each qualifying turn leads to an admitted successor whose every legal next draw still meets the threshold. See [value theory](REFERENCE.md#value-functions-for-online-safety). |
| Raw-bit linear policy | Find a finite support and affine coefficients for which the actual fixed argmax preserves the support on every legal draw and the actual init passes entry. See [linear policy](REFERENCE.md#linear-policy-on-raw-board-bits). |
| Impossibility for raw-bit affine play | Cover every fixed coefficient assignment by legal losing play from empty. The checked T→O witness supplies an actual local conflict. Prove its turns are forced or supply another cover of the coefficient space. See [affine obstructions](REFERENCE.md#obstructions-to-a-raw-bit-affine-policy). |
| Compact score banks | Fit short lists of affine forms per action and prove closure of the actual max-score selector plus entry. The four-board repair verifies two drops. |
| Entry from empty | Prove the initial state belongs to that family, or give a safe online policy that always enters it after finitely many draws. |
| Height-one renewal at six rows and two holes | Ruled out. A complete inverse and independent replay show the adversary can prevent a height-one board at every exhausted-bag boundary after the start. The broader closed-family obligation remains open. |
| Search completeness | Move enumeration and deduplication retain exactly one representative of every in-bounds successful outcome within the height envelope. Positive beam widths prune that list and support only witness discovery. Even with width zero, the search commits to a first successful local tree. An impossibility result would require exhaustive coverage across conflicting roots and visible turns. |
| Certificate soundness at scale | Keep producer and checker separate. Bind exact inputs, all moves, all draw branches, endpoints and output bytes. UNKNOWN or capped work cannot certify a negative. |
| Independent kernel check | Run the optional `make verdict` backend on the current proof closure. Ordinary Bend checking is a distinct result. |
| Scalable board codec | Prove universal modular height rank/select equivalence and the count bounds for guarded native construction. Prove that every successful packed image replay gives exact rank and select, establish builder acceptance under explicit size bounds, and add a checked byte-level interchange format. Extend the wide representation to positive-hole keys, verify the wide query path and its native bounds, unify the positive-hole and zero-hole builders, and resolve the independent kernel export of the generic exact-count premise. |
| Compact algebraic board codec | Bind a valid configuration once to construct dense encode and decode functions, with an explicit memory bound and no board enumeration. Use the checked binomial weights and cache transparency to prove that required and forbidden masks, reconstructed prefixes, and the column convolution count exactly the residual board language. Prove the native arithmetic bounds. Assess sparse tables and faster queries across the supported shape range. Verify exact arithmetic and construction across the catalog. |
| Reachability exclusions | The production cursor’s accepted words are unreachable from empty by the checked full-height theorem. Structural inclusion, exact reference subtraction and dense reference rank/select are checked for the combined exclusion. The native exclusion-offset walk agrees with the counted exclusion tree at every valid prefix. Natural-number rank correction using that walk is exact. Multi-digit and lifted scalar subtraction are exact and canonical under checked input bounds. The structural native selection walk agrees with table selection given exact canonical counts at every prefix and matching leaf tests. The filtered selection walk agrees with retained table selection under the same premises and a two-digit starting exclusion count. The production starting exclusion count fits in two digits. Exact canonical counts against the residual automaton suffice for the native selection premise on its reference tree. At every fitting raw prefix the residual reference equals the original catalog subtree, preserving both descendant weights and leaf tests. The public counter now supplies exact canonical weights at every fitting prefix, and the native structural walks agree with the catalog at every suffix. The compiled counted and mixed plans store the exact retained capacities and their native ID guard is exact. The guarded public decoder now agrees with dense retained selection for both counted formats. Verify the earlier 3,672-layout filter end to end. Split-hole bucket counts are exact and every accepted split word decodes to a board unreachable from empty. The original and split buckets are pairwise disjoint at every prefix. The opt-in mixed format uses the six-bucket sum. Exact native prefix masses, structural inclusion, unreachability, subtraction and dense reference rank/select are checked for all applicable keys. The mixed root exclusion count fits in two radix digits. The mixed native offset walk and natural-number correction agree with the reference. Mixed native selection agrees with the reference given exact canonical structural weights, matching leaves, a canonical index, and a fitted removal count. The structural rank proof now discharges the exact-weight premise and checks that successful IDs fit the eleven-digit allowance. The public encoder checks exact canonical retained ranks and both native round trips now check for the counted and mixed formats. Develop one-hole prefixes and evaluate larger workloads. See the [checked codec results](STATUS.md) and [exclusion laws](REFERENCE.md). |
| Roof-family exclusions | The executable gapped-ceiling filter preserves every legal history from empty. For playable-height boards its exact result depends only on the column heights and their upper five bits. The native representative projection commutes with the raw byte transition and preserves each compiled interior gate and the complete terminal test. Each shifted destination coefficient equals the single compatible source coefficient under the exact hole cap and parity reversal. The direct upper histogram agrees with the scalar raw-word recurrence at every masked bin. The counted raw words agree with a forward column recurrence that discards over-cap cursors at each step. The forward recurrence commutes with the compiled geometry projection and gives the direct histogram through the representative terminal sum. The intermediate native scan adds exact sums for arbitrary geometry-and-label observations under additive digit arithmetic. The native seed gives one empty-word score, and terminal indicator weights give the exact admitted coefficient. A single byte's pullback is a weighted fold over the original bins, and pointwise addition of continuation scores adds their observed totals. On perfect tables through depth 31, the native span's weighted contribution equals the whole-table contribution when the slot bounds and outside-open invariant hold. A grouped slot's contribution equals its spectrum observed by the sum of the admitted original byte scores, computed independently of the stored coefficients. The completed intermediate layer observes the destination score exactly as the source observed under the pulled-back score, under additive digit valuation and the checked source invariant. The completed terminal scan adds the pulled-back source observation to the selected histogram bin. Sparse term extraction preserves the exact reserved digit, and the one-column native scheduler returns the corresponding weighted count. The actual initialized prefix scheduler gives the recursive backward score from one empty history whenever it completes, assuming exact arithmetic for the intermediate and terminal addition wrappers. Connect that score to the representative word count and discharge both arithmetic premises. A native rolling count handles one fixed profile word and arbitrary fixed cells. The row weights, gate, hole identity and terminal selection are checked. The segmented counter factors out the shared lower rows of the height-17 subset. Hole addition, the combined budget and residue, and wide multiplication are checked. A checked upper-eight law and a bounded native producer cover the height-17 subset. The producer keeps three columns and row summaries while using checked rolling geometry, ceiling and parity laws. It counts upper groups for prefixes within its Cartesian-product allowance. A bounded two-layer counter merges geometry keys with guarded capped-run representatives. The guard preserves height and each canonical lane’s fit and distance comparison, and the class laws lift those observations to the original canonical window predicate. The geometry projection preserves the window, successor and terminal decision under the bin guard. The coefficient laws establish exact join and capped column shift by hole count and parity. The grouped choices preserve additive contributions and charge each original byte once. The relaxed geometry and weighted row-correction laws permit removing explicit upper-row summaries. Two native counters agree on the exact 85-hole root count, which reduces the minimum fixed-width capacity from 198 bits to 197. An opt-in dense walk handles whole configurations and fixed-prefix suffixes. Checked interval laws prove that the actual branch guards accept exact canonical counts and reconstruct the right-child weights, and that retained subtraction is exact. Checked walk laws relate the actual encoder's numeric rank and the decoder's canonical-ID behavior to the same retained reference under a shared interval and leaf invariant. The fork constructor derives that invariant from exact canonical parent and zero-child receipts plus both child invariants. The checked prefix laws identify the native mask splitter with physical cell observations, factor the masks at the band boundary, and identify row-correction options and lower-row forced and free cell counts. A native correction law proves the wide mixed-class result from exact canonical receipts for its three input domains. The shared native deposit reads the original bin and changes just the leaf selected by the array's masked address. The checked direct upper terminal deposit is bounded by seven holes per column and the terminal cap. The small-array laws verify allocation depth and mask-and-descent through 201 slots. The occupied-span laws check the production updates to the span and equality of the native scans under exact read witnesses. Fresh arrays supply the starting read witnesses. Exact read-after-write laws preserve width and identify the edited leaf of each native set and deposit. The symbolic route laws connect the leaf tests to logical indices at every merge depth, and native allocation supplies a perfect-tree witness. Native sets and histogram deposits preserve this shape. The merge layout laws check the production capacity and mask, and bound the actual seed and next-probe addresses. Pointwise span write laws verify fresh and seeded reads and preserve an open read outside the returned span of a successful insertion or covered coefficient replacement. An occupied read must be covered if the prior outside-open read witness holds. The bounded native insertion proof preserves the whole-table outside-open certificate, array shape and span bounds after any successful insertion. Native seed establishes the combined invariant and fresh layers supply open-read witnesses. The certified scan laws derive all read witnesses and equate the actual grouped stage scan with the full-table scan, including fuel and cutoff outcomes. The grouped destination scan preserves the full invariant for any layer it returns. The scheduler induction establishes the invariant on every reached source layer. The public native merge query returns identical full-table and occupied-span reports under the supported depth bound, including count or cutoff, work and peak sizes. The weighted emission laws verify each logical bin and its exact additive mass under explicit bounds and a symbolic positive digit radix. The histogram allocation, geometric shift bound, and bounded coefficient merge are checked. The native finisher preserves the exact ordered nonzero hole/parity pairs, with in-range reads for all admitted labels. The prefix-derived schedule has at most ten stages and each group preserves the original byte bounds. The exact successful probe reads and replaces one in-range open or matching slot. The pointwise native array law propagates this edit to the layer invariant. Fresh and seeded layers establish the hole bound, the production coefficient join and offer preserve it, and emitted intermediate coefficients obey the seven-hole increment. The terminal shift fits the actual histogram when the total bound is at most 70. The complete native grouped scan uses each source read's bound, preserves the destination bound and covers cutoffs. Each stage of the actual prefix-derived schedule has bounded bytes. The production scheduler carries the bound from its seed through every live intermediate scan and supplies a total bound of 70 to the final scan proof for each prefix. A shared spectrum valuation and the native array sum law prove exact additions for every successful native keyed insertion under additive arithmetic. Every running intermediate advance adds the exact shifted and capped coefficient under an additive valuation. Factored addition and the entire explicit sparse merge are checked at the 2^37 radix. Each completed grouped expansion adds the exact sum of its admitted original bytes, and a completed native intermediate scan adds the sum across its real source span. The complete native terminal scan adds each bin's guarded span sum and preserves the histogram depth. The source support and byte bounds suffice for every deposit and every allowed label has an exact in-range read. The direct representative backward count equals the actual masked reference histogram read at its production depth for every prefix and reserved hole/parity label. The forward schedule supplies the geometric 70-hole bound independently of the configured cap. The scheduler now uses the direct recursion with the native representative callback. Its concrete production specialization and the reference read agree on the same count expression. The native result takes additive valuation premises, and the reference transport takes the separately checked selector equality. The native lower fold preserves the cache and computes the weighted total under its arithmetic premises. Paired upper views with equal coefficients at each label give equal valued results through this fold, including zero suppression. The reference readout preserves its positive counts and exact pair order for a supplied lift, with an exact snapshot for any native histogram. Under the explicit arithmetic premises the reference readout and native lower fold give the exact weighted sum of its natural bins. Equal reserved sparse reads give equal valued weighted totals, and every completed scheduler result has the required paired shape. The prefix and receipt laws plug in the common exact continuation count at each reserved label. The two input adapters check separately and the combined proof closure exceeds the CPU cap. The factored band product, including the early end of digit splitting, is exact at symbolic factors and at the production radix. The explicit guarded deposit, scalar lift and multiply-and-add used by the native path have exact symbolic and fixed-factor laws. Specialize the weighted receipt proof with those operation laws within the checker limit, and discharge the separate arithmetic premises of the keyed scheduler. The actual lower scatter and single-row layer now compute their observed convolution under the add and scale equations. The logical-index law follows from a support bound on the nonzero source coefficients and the row width. The seeded sweep maintains that support and depth at every row, including in the production 12-by-10 lower band. The native sweep coefficients equal the corresponding natural-number polynomial coefficients with exact binomial row factors. The production cache builder and weighted join now connect those coefficients to an exact merge receipt for a supplied closed upper spectrum under digit arithmetic and address premises. The physical row language accepts exactly the positioned mask-constrained words. Under row-mask consistency, its population histogram equals the binomial factors throughout the full lower sweep, and the weighted receipt uses those factors. The lower product now counts the explicit lists of complete row-word assemblies, with one occurrence per accepted word in each row-table expansion. The next bucket contains one copy at the exact combined total when the predecessor and row each occur once, and zero when either is absent. Direct row-bit inspection characterizes the single allowed population within the enumeration range. Physical inspection now supplies the zero-or-one occurrence witness for the whole actual group enumeration, and the empty seed supplies the first predecessor. The full seeded sweep now characterizes occurrences for every width-correct sequence of row words at each in-range bucket, including rejection and capacity overflow. The row recipe and rectangular grid now round-trip, rectangular transposition is involutive, and native U32 reads and reconstructions agree at each lower cell. Native column masks and physical occupancy now determine the exact lower occurrence under matching widths and the native word height. Arbitrary prefix observations split into the lower gate and the shifted upper gate. The segmented receipt now equals the sum over all lower buckets filtered by the joint hole and cell budget for the supplied upper labels. On the production parity gate the individual band's hole counts add to the combined hull charge and storing upper parity suffices. The raw prefix histogram now counts an explicit list of physical upper assignments per observed address. Native column options contain each permitted byte exactly once and carry its exact cell and hole counts. An accurate upper word's cursor has the physical total holes and parity. A complete layout has exactly one occurrence when its unique native replay accepts for the observed address, and zero otherwise. For each reserved hole/parity address, the occurrence is exactly the terminal test and the physical label of the proposed upper layout. Native prefix masks are disjoint and give consistent lower rows. The supported production merge receipt now has the joint-budget lower assembly count for its emitted spectrum under the digit arithmetic premises. The packed-layout laws compose the native and reference per-label count contracts into a weighted count of explicit upper layouts. The receipt law transfers this count from the joint-budget receipt and preserves deferral. The proof entries remain separate under the checker cap. The upper and lower grids are now bijective with a complete column grid, and their native readings, prefix masks, cell populations and tall-board hole totals agree. When the highest row is occupied, the catalog structural row tests agree with the lower population gate and upper native mask test. A native upper terminal applied to the represented byte word uses the same mask gate. When native prefix options select a complete byte word, the trace and its ceiling and right-wall gates agree with the canonical roof exclusion on those physical columns. The option schedule now selects every width-ten upper word whose bytes satisfy the range and the native prefix masks, preserving the exact codes. The concrete projection erasing the lower twelve rows preserves roof exclusion on playable boards with every column at height 17 or higher. The full-board trace law derives the native byte range from playable tall columns and reconstructs the corresponding physical projection from the selected codes. Under compatible upper prefix masks the compiled trace now equals the canonical exclusion of the original full board. A reserved upper bin now has exactly one occurrence of a compatible tall board’s upper layout precisely when the canonical full-board roof predicate, physical row test, hole cap and bin label pass. The row test agrees with the catalog summary and with the typed eight-row grid. The weighted sum is now the length of an explicit list of upper and lower completion pairs, and a completed native receipt inherits that count under its existing contracts. The filtered lower list has exactly one copy of an inspected eligible layout or zero otherwise. Within a reserved label the exact pair multiplicity is the product of the upper multiplicity and that lower occurrence. The full pair list now has an exact zero-or-one occurrence indicator for each inspected pair across all labels. Its only possible contributing bin is the physically measured upper hole/parity label. A native board projection law uses the separately checked canonical geometry equality to give the same indicator on the board’s extracted bands. The native and typed board projections agree. The weighted sum counts the reconstructed board list with exact zero-or-one occurrence under the reference gates. The lower row and prefix gates and the upper hole and cell totals agree with the canonical observations. The upper trace has exact range and prefix admission and guarded canonical geometry. The band budget agrees with the catalog. The typed grid produces the same playable game board, and canonical roof exclusion implies the occupied ceiling premise. The canonical occurrence law proves exact zero-or-one membership in the explicit population for every 10×20 grid, prefix, and hole cap. Its conditions are the per-column height floor, prefix match, roof exclusion, and the structural catalog decision. The upper-label bounds follow from the geometry and combined budget. The fixed-limit native receipt now carries the exact physical board count whenever its scheduler closes, under the stated arithmetic equations. The compiled upper selector and raw histogram premises are discharged. The adaptive middle branch calls this same fixed-limit counter before any row-correction fallback. The fixed-radix receipt discharges guarded deposit, fused product, zero and one. Connect addition, its merge wrapper and row-weight scaling to the exact digit equations. The direct enumeration branch has a fixed-radix receipt for the same population under the scatter addition and row-weight scaling equations. The empty-option branch returns exact zero for all supported prefixes with an unavailable upper column. Every label and the entire physical population are empty. Each row correction preserves the first non-exact child receipt or yields the exact canonical mixed-row count given three sound exact children. The native recursive correction now has a soundness law under relaxed-leaf and physical-row-partition contracts. Its production prefix guards are verified for complete conflicting subtrees, so skipped counts require no separate premise. The full-height correction theorem uses the checked physical partition and assumes leaf correctness only within the query it proves. The actual forced-row schedule enumerates exactly the masked physical layouts and their total is the expected leaf count. Under the digit-addition premises, every reserved bin in a completed native relaxed spectrum counts exactly its physical upper words. The finite dot product over reserved bins has the same total as the weighted physical layouts for the actual forced masks. The native sparse readout and lower join give the physical count and preserve the scheduler counters under the stated arithmetic premises. Both branches of the production option guard now return the physical count of the compiled masked schedule under the stated digit equations. An empty option column gives exact zero. The native band join preserves digit normalization given normalized lower coefficients and emitted upper labels. An exact normalized value bounded by a canonical structural capacity inherits that capacity’s limb limit. The masked physical value equals the zero-mixed-row count of the prepared full-height row query. The actual lower-row weights are bounded by 1,716 and native scaling has its exact value and preserves normalization within that bound. Every returned cache for an actual full-height prefix has normalized lower coefficients, using the checked native adder, bounded scales and the normalized seed. The actual forced-row scheduler produces normalized upper terms under its configured native additions. Every exact full-height masked count receipt is normalized, including the zero branch of the option guard. The proof covers the seed, grouped scans, intermediate layers, and terminal histogram readout. The native join now preserves normalization from an actual normalized cache and spectrum, including a runtime array snapshot. The correction uses checked native normalization at each configured depth and supplies both exact native addition equations. A full-prefix witness has relaxed count one and structural capacity zero. The physical lower-band weights and masked path bound now give a checked symbolic raw population ceiling, with exponent 291 for the native prefix masks. The binary ceiling now fits the configured eleven-limb budget, and a normalized exact count within it is a canonical weight. The prepared receipt proof now converts exactness and normalization into the correction contract for the actual compiled masked reference count. The composed theorem supplies the exact-count witness from the actual native masked scan under the digit equations and normalization premise. The fixed native correction now consumes these receipts at the actual correction depth and returns the canonical seven-mixed-row population. Its addition, scale, deposit and accumulation equations are discharged in one composed Bend check. Both public adaptive correction routes return the exact fixed-core receipt under their branch conditions. The public correction law composes these equalities with the native core count. The checked reference with an explicit prefix predicate gives the structural capacity bound for the corrected exclusion count. The corrected leaf and the canonical histogram terminal now contribute the same weight for each completed packed upper word. The complete compiled choice schedule now preserves that weighted equality for any lower coefficient model. The correction root law specializes it to every full-height native prefix query with the actual lower coefficient model. The canonical histogram and layout readout agree with the unbinned sum over the complete prefix schedule. The composed Bend proof identifies that sum and the corrected root with the cardinality of the canonical physical-board population for every full-height prefix. The physical grid converts bijectively to the structural codec word and preserves both board statistics and observed prefix cells. The generic word-population law identifies exact occurrences with the reference tree count. The interval law preserves the whole population length when every word observes the fixed prefix. The physical occurrences now agree with the removed reference rule carrying an explicit prefix predicate. Structural capacity in that reference is exactly the excluded physical count plus the retained count. The checked subtree partition identifies the physical exclusion count with the removed weight in the ordinary reference subtree. The physical zero- and one-child exclusion counts sum to the exact parent count. The bounded retry composes exact count receipts across those partitions and preserves the limb limit under the stated capacity premise. Its fixture recovers an exact plan at a per-call fuel where the ordinary backend defers. The checked route identifies that subtree and the corresponding native cursor and nonempty query. The route receipt law derives a canonical zero receipt when the exact structural weight is zero. The public dispatcher now selects the known direct route and keeps completed intermediate results. Prove that the native structural weights and all adaptive exclusion receipts supply the reference counts and lift the invariant through the complete plan. Given that invariant, a counted retained reference, and its exact canonical root capacity, the encoder fits the public digit bound. Under those premises the native operations recover the original board and canonical ID. The first four zero bits now open a checked exclusion-free interval without preparing the full root. The prepared slice reuses a resolved path for clustered queries while preserving enclosing IDs under the checked readiness premises. The reusable split cache now preserves ordinary walk outcomes after any successful hint sequence, including on branches with no stored split. Each hint resolves at most one path. The CPU-only cold full-root build completed with the same exact capacity, while a cold full-board round trip beyond the leading interval reached the 1,200 CPU second cap without a reported result. The fused counted emitter preserves the entire old metered emission result for both destination types and reduces work on the matched CPU workloads. The sparse encoder now obtains the exact retained rank and canonical digit budget given exact guarded receipts for the intervals skipped along the queried word and an exact leaf receipt. It requires no native root exclusion count. Compose these premises from the physical population and the supported structural weights. The sparse decoder now checks reference selection for every canonical rank from exact zero-interval and leaf receipts, rejects malformed digits before counting, and has both public inverse laws under their shared counted reference. Neither operation prepares a native root count. Closing the actual adaptive receipt premises and reducing cold full-board latency remain open. A staged ordinary full-board run reached 1,800 CPU seconds during encoding. The prepared upper-spectrum plan now agrees with the native charged correction for arbitrary fitting prefixes with identical upper masks, including the complete seven-row recursion and public guards. Connect the adaptive counter cache and sparse rank path before claiming a full-board speedup. Focused multi-hint benchmarks measure amortization only. A separate first-gap argument checks fit and contact for an active aligned lane. The guarded reduction does not require that argument or a completeness proof for the profile reader. See the [local laws](Proofs/CodecRoofLocalLaws.bend), [board law](Proofs/CodecRoofBoardLaws.bend), [class laws](Proofs/CodecRoofClassLaws.bend) and [counter](REFERENCE.md#reachability-sampling). |
| Board codec correspondence | Prove the streaming structural rule agrees generally with the original Bend predicate. Add the remaining Rust exclusions and prove raw-board packing and exact Rust rank agreement. Keep reachability and snapshot compatibility explicit. |
| Rust correspondence | Bag masks and reveals agree exhaustively, and the checked placement panel and ranked loss replay agree. Prove general packed-board, hard-drop, clearing and loss correspondence with the canonical engine. |

The opt-in [grouped roof counter](Tetris/CodecRoofBound.bend) has checked
multiplicity, score equality, and native emissions. The checked masked
scheduler now propagates readiness and geometric support, and returns
the same terminal bin values as the relaxed backward recurrence under
the exact scaling and addition premises. The charged lower-row join
checks the physical value of each exact masked result under the
arithmetic premises, including zero on the empty-option branch.
Every production scale has a multiplier of at most 240, and the
initialized charged scheduler emits normalized terms under the
arithmetic closure premises at a symbolic radix. The seven-row
correction proof applies to canonical charged leaf counts. The configured
native measure now returns normalized digits through the actual upper
scheduler and lower join, including the exact-zero guard. The composed
charged correction now gives exact canonical counts against the common
weighted model for the configured counter. The checked adaptive route
uses this correction on large products and deferred intermediate merges.
The composed charged correction receipt now checks the physical
population directly for every fitting prefix. Compose the remaining
adaptive routes and the leaf contracts with the root plan and the native walks.
The one-plan cache preserves the configured adaptive receipts, and
the cached sparse encoder and decoder agree with their ordinary sparse
results for every key, prefix, input and fuel. Measure cold full-board
queries across the retained range. The prefix-block rank and comparison
laws allow exact earlier-column counts to replace individual bit steps.
The skipped-mass partition proves structural rank correction by the sum
of those removed masses. The native range filter preserves the exact
selected-column multiplicities and every other option list. Weighted
mass partitions at any column and the range commutes with forced row
masks. The actual recursive range correction checks from canonical
narrowed leaf receipts, including conflicting-prefix zero shortcuts.
The empty-option leaf has matching exact zero native and reference counts.
Every exact native range leaf returns normalized digits. Its nonempty value
matches the weighted schedule under the existing arithmetic contracts and
the weighted schedule fits the existing raw-leaf count bound. The composed
native leaf now supplies canonical receipts to the forced-row reference.
The guarded configured correction now returns the canonical
seven-mixed-row range model count whenever it completes. Connect this
range mass to physical prefixes and compose it with the lower-bit walk.
The generic mixed-row induction lifts a split at every forced-mask leaf
to the final corrected counts. Instantiate it with both byte intervals
before relying on a prepared root complement. Big-endian bit value
and chronological prefix order now agree at every width. The actual
shifted byte of a playable column has the value of its first eight
codec bits. A strict prefix count on an exact word population now equals
the union of skipped subtrees. The narrowed schedule enumerates the exact
strict subset of upper words at each histogram address, preserving their
order and multiplicity. The seven-row narrowed model equals that
selection weighted by the original lower completions. The weighted
readout counts exactly the selected physical upper and lower pairs.
The native cutoff names the same column at every position in the encoded
word. The seven-row range model now counts the selected full boards
under the native shift-and-compare cutoff. The alignment and transport
laws carry a full-word cutoff to the unread suffix and preserve the exact
mass on a population that observes the fixed prefix. The guarded native
range receipt now supplies the exact count of physical boards. That
physical range count equals the skipped mass in the ordinary reference
tree at a column-aligned prefix. The standalone native receipt composition
now checks through the guarded implementation. Use it in a complete
native rank and select path.

The fit-only gapped-ceiling filter is checked against full-height
histories. Height and four top cells determine each fit, and the fixed
top eight rows suffice for columns of height at least 16. The guarded
representatives preserve canonical fits. The 85-hole sample exceeds its
bit-width threshold even for this height-16 subset. Check the actual
counting schedule and complete-prefix counts, including the upper
mixed-row gates and dense encode/decode, before assigning IDs.
Full root prototypes agree on the 197-bit capacity at cap 85.
Right-aligned windows preserve each canonical fit, including after
substituting guarded representatives. Prove the cheaper capped-run
symbol sound after vertical-I screening, prove the earlier scheduler
covers the canonical board-wide scan, and show that raw byte charges
give the exact completion multiplicities.

The executable [row sweep](Tetris/CodecRowSweep.bend) now uses two
rolling layers of grouped counts. Its local laws check binomial
multiplicity and the empty and full row decisions. Prove that
each reachable column-major prefix reconstructs the intended
masks and remaining budgets, that grouped transfer preserves
the count of labelled row histories, and that the rolling table
represents those counts. Then lift the exact suffix count through
the scalar and wide rank and select routines. The wide constructor
uses short base-`2^37` counts and can construct every valid catalog
key. Prove table-index and native limb bounds, that reachable
counts satisfy the checked comparison's digit validity premise,
exact borrow, scalar-count safety on short reachable suffixes,
and exact accounting on reachable prefixes. The geometric and
unread-cell cutoffs, per-bit charge, live budget payment and restored
balance across a step now check. The column-portion law identifies the
partial word and accumulated masks whenever a fitting single-column scan
ends live. The catalog-prefix laws now derive the packed geometry and
exact remaining hole budget from the actual bit list and the initial
cursor. The budget law covers rejection too. The occupancy law ties
the live residue to the count of consumed filled bits modulo the
catalog modulus. The three observations give the exact residual
acceptance decision. Top-first packing agrees with the old catalog
mask for each column. The typed-word split preserves the input bits
and folds to the original catalog's full statistics. Native budget
and residue gates now agree with the natural tests at every valid key.
The full-statistics fold now agrees with the prefix observations,
so the initialized residual and catalog tests agree on every complete word.
The counted reference trees are equal and the residual cursor's
reference mass equals the catalog subtree count at every prefix.
Prove the native row-transfer counts against that mass.
Lift the checked nonempty/empty
partition to complete row histories and show its count agrees
with the grouped transfer whenever the cap cutoff holds.
The split multiplier checks both stage bounds and the outgoing
carry. The unrestricted row loop's weights are bounded at widths
through 14, and a valid in-range nonempty query fits that width.
The binomial factors are bounded for groups up to thirteen cells.
Decoding an in-range natural table index bounds the active columns,
holes, and residue. The per-row hole cutoff, active and occupied bounds,
and affordable destination slot bound now check. Each admitted native
deposit changes just that logical slot and preserves array depth under
the explicit allocation bounds. The actual transfer checks its guards
and the two first-column choices add their modeled weight under the
addition law. The grouped loops add the exact two binomial-weighted sums
under the addition and scaling laws. The source dispatcher connects
those sums to every in-range decoded entry and checks the dropped-cell
cutoff. The source-layer scan computes the corresponding grouped sum at
each destination. The native tally equals the sum of the selected
residue-lane reads. The initial table has exactly one unit at slot zero.
The per-row sum equals a coefficient-independent natural matrix update
under sound zero testing. The complete initialized tracked scan preserves
the resulting natural coefficient vector, and the actual terminal
tally equals its matching residue sum. The labelled-row tree partitions
every physical suffix row by its unique dropped and opened quotas.
Each group has the exact product of binomial sizes, and its successor
active count and row population match the concrete bits. The physical
row laws preserve both first-cell choices, geometry gating and grouped
destinations, and affordable rows fit the enumerated ranges. Every
matrix entry agrees with the group counts for any matching active mask.
The direct physical row enumeration gives the same entire matrix entry,
including words cut off by the hole budget. Concrete expansion keeps one
occurrence per accepted row choice. Every seeded layer fits the logical
table and round-trips its projected state. The next layer's histogram is
the sum of each source occurrence's matrix weight. Grouping occurrences
by slot preserves that weight. The initialized natural matrix vector
matches the concrete population after every row, and the native tracked
counter computes the corresponding residue tally under its arithmetic
and allocation contracts. The residue tally counts each occurrence with
the requested recorded residue exactly once. Each counted occurrence
can retain the complete physical row words with a proof of their number
and replay result. A full row sequence contributes one copy when replay
succeeds and zero copies otherwise. The packed column-major layout
round-trips and yields the exact masks in the catalog's column extraction.
The residue-filtered population preserves the tally and has one copy of
each word whose replay succeeds with the requested residue. Replay
records the exact catalog cell remainder. The prefix residue formula and
the replay residue check agree with the complete-board condition given
an exact prefix residue and an exact restored cell split. At the live
cursor for a typed sequence of whole columns and a partial column,
these premises follow from the supplied words. The catalog's row geometry
agrees with applying the actual row guard to the whole board, including
leading empty rows. Its split-column test agrees with the whole-row test
when supplied exact occupancy and fullness flags. The live cursor has the
exact union and intersection of the completed columns and the packed open
slice. The row decoder recovers the actual current row and occupied
region above it from the completed-column fold and a typed row split.
The split-step proof combines these physical flags with the exact
union of the already replayed pending rows. This replaces the sweep
geometry check with the catalog's row rule at a single step, with the
existing fixed-bit and debit tests. The initialized native completed
column fold now supplies the exact row context throughout a complete
replay. The row debits equal the physical hole count of the pending
rectangle, and monotonicity replaces intermediate cap checks with
the catalog's single final comparison. Prefix admission now combines
the full board's row rule, the supplied fixed-mask checks, and the
pending rectangle's catalog hole budget. Independently, the actual
factor context's fixed-cell replay admits a pending rectangle exactly
when the first column's physical top slice matches the supplied prefix.
The actual live cursor's restored cap and the hole charges of its
completed columns sum to the clipped initial cap. Adding completed
columns to a packed continuation adds exactly those charges. Together
these results give the original catalog hole gate for the assembled
word. The packed continuation's catalog measure agrees with its
decoded physical grid, and the live factors supply the same restored
cap and completed-column geometry to that replay. Its admission uses
the original whole-board hole cap, the joined grid's geometry and the
actual fixed-cell check. Decoding the assembled packed word produces
the same joined grid and catalog statistics. For a restored suffix
at a live cursor, residue-filtered replay now agrees with the original
catalog predicate conjoined with the replay's fixed-cell check.
For arbitrary packed candidates that check now compares the decoded
top slice with the consumed bits. It passes for every restoration of
the live prefix, so replay agrees exactly with the catalog leaf test.
Collecting the restored board agrees with collecting only the unread
cells from the reference route's saved buffer. After stripping the
supplied top slice from the encoded replay population, every unread
suffix now occurs once exactly when the reference leaf accepts it, and
zero times otherwise. Every encoded replay word has the fixed slice,
since each successful placement satisfies its fixed mask. Stripping
preserves the whole population's length, and the context-sized reference
count folds its exact occurrences into the original catalog subtree.
This holds for a live cursor at the typed nonempty prefix.
The actual native call uses that decomposition and the same restored
factors for both dispatch paths. When it selects the tracked path, its
numeric result equals the original catalog subtree under the arithmetic
contracts. The actual dispatch supplies the logical table bound's
dimension and cap premises, and the production depth calculation now
proves the array fits those slots. Both omission cutoffs
now establish the original whole-board hole gate for every restoration
of the live prefix. Each unrestricted coefficient bin now equals the
explicit count of physical row choices under the started-history gate,
with exact catalog remainder selection. Projecting explicit history
lists to their lengths now commutes with the production scalar update
and the initialized scan, including its optional residue-zero history.
The native untracked dispatch gives the length of the same list at a
typed live prefix under checked scalar arithmetic or the generic
arithmetic contracts. Each physical row extension now preserves exact
predecessor multiplicity under its gate, with one valid source
contributing for a known predecessor residue. Restoring the empty
history contributes only to the all-zero layout in lane zero. The
complete untracked occurrence count now agrees exactly with
single-path physical replay. With aligned masks, the full replay's
leading status agrees with physical occupancy. Its acceptance and
residue agree with the whole-board geometry, fixed cells and physical
remainder. The actual saved prefix supplies the alignment and verifies
the original hole cap at untracked dispatch. For every unread word,
the restored layout has exactly the original catalog leaf occurrence.
All emitted layouts now have the exact height and obey every fixed
first-column mask. Encoding preserves multiplicity, and the actual
live prefix's fixed top word can be stripped from the packed
population without losing any elements. The stripped population
length now equals the original catalog subtree count, and the
actual untracked scalar counter returns that count. The generic
counter has the same result under exact addition, free scaling and
lifting. The scan now preserves any per-value invariant with closed
addition, admissible coefficient scaling, and valid seeds. The
production digit operations discharge these premises and normalize the
unrestricted scan at catalog width. The executable wide-digit
`count_with` call inherits normalization at each valid typed live
prefix when dispatch skips tracking. That same call now represents the
exact catalog subtree count at the production radix. The binary suffix
bound gives the eleven-limb certificate up to 291 remaining bits.
The public codec selects that kernel beyond its 47-bit scalar threshold.
The scalar fast path now supplies exact canonical catalog weights
from 5 through 47 bits on both hole-tracking routes. The at-most-four-bit
shortcut returns the same canonical catalog weight for every fitting
prefix, including terminal states. The checked prefix decomposition lifts
both scalar routes from typed columns to arbitrary chronological prefixes.
Every fitting rejected prefix has exact canonical zero weight at any
suffix length. The combined typed live law covers all three branches
through 291 unread bits when hole tracking is skipped. The full catalog
digit bound now applies to the executable unrestricted wide scan.
The raw-prefix composition gives exact canonical weights without a separate
suffix-size bound when the reached cursor skips hole tracking. The proof
reconstructs the actual tracking decision from the chronological prefix.
The actual tracked wide count is exact, normalized and fits eleven
digits at every valid typed live tracked prefix. The public weight law
now covers every fitting chronological prefix, including both wide routes.
The structural rank and select walks now agree with the catalog at
every fitting suffix, including both round trips for canonical IDs.
The compiled structural root and both counted filtered capacities check.
The shared ID guard is exact against each certified capacity. The public
filtered decoder now composes the guard and structural counts with the
checked retained selection. Public filtered encoding and both native
round trips check for the counted and mixed plans.
Symbolic factored wide arithmetic is checked
for the whole tracked path. Natural packing and decoding are
mutual inverses on the logical table. The tracked table and its
native addresses fit for bounded states at catalog dimensions.
Relate the remaining limb arithmetic model to native word operations.

The checked composition law `return_search_verified_new_game` covers every
finite legal draw prefix for a verified family. The companion
`return_search_verified_lookup` proves one visible-turn policy reproduces each
recorded move. The overnight pilot seeks a concrete family that satisfies the
verifier. Its resource limits and UNKNOWN results leave the question open.
