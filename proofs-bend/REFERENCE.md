# Bend game and proof reference

## Game

The board has 20 playable rows and 10 fixed columns. Only hard drops are legal;
there is no hold or future-piece preview. Each bag contains O, I, S, Z, T, L
and J exactly once, in any order. The player sees the current piece and may
know which pieces remain in the bag.

[Tetris/Game.bend](Tetris/Game.bend) stores ten U32 columns in physical order.
Bits 0–19 are playable cells; higher bits retain overflow until row clearing.
`State` also stores remaining bag membership. `init()` starts empty with a full
bag; `draw(state,piece)` refills an exhausted bag at the next draw, removes the
selected available piece and rejects an absent one; `play(turn,rotation,column)`
returns Invalid, TopOut or Played with the complete successor and line count.
Placement clears rows before testing loss. The canonical Rust engine is
[crates/tetris-game](../crates/tetris-game). The finite-policy
replay described in [STATUS.md](STATUS.md) uses the Rust engine directly.
The replay adapter translates the rotation numbers for the two vertical
J sprites. A formal correspondence proof for arbitrary moves is still
required.

The [placement ceiling law](LAWS.bend) bounds the full-row mask after
a merge from any live board. At column zero the right edge is unchanged.
For every other selector the left edge is unchanged. The unchanged column
has zero bits at rows 20 and above, so those rows cannot be full. The proof
applies before row clearing and uses only the live-board premise.
`placement_overflow_row_sprite` further identifies every row at index
20 or above with the corresponding row of the exact dropped sprite.
It uses the live parent column bounds and the exact merge union.

`filter_row_provenance` gives the exact new index of an in-range,
unmarked row of a symbolic word when every marked removal lies below
it. Stable filtering preserves the row's bit at its original index
minus the total removal count. The law is independent of the placement
and full-row rules, so it can be applied once those rules identify
the mask used by the actual clear.

`placement_clear_row_19_source` applies that index law to the actual
four-step clear after a merge from a live, normalized board. If the
full-row mask has `k >= 1` marks, the ten bits at row 19 after clearing
equal those at row `19 + k` before clearing. The source stays inside
the 32-bit column representation by the four-row clear bound.
`placement_clear_row_19_is_sprite` composes this with overflow
attribution, so row 19 after the positive clear is exactly the sprite
row at index `19 + k`.
For actual accepted draw and play, `successful_draw_clear_exact`
identifies the successor board with this raw clear result and the
reported line count with the full-row mask population. Its premises
are a normalized parent board and an exact `Played` outcome.
With a live parent and at least one line cleared,
`successful_draw_positive_clear_row_19_is_sprite` identifies the
successor's top row with the exact landed sprite at row
`19 + lines`.
For an accepted zero-line outcome from a normalized parent,
`successful_zero_clear_is_merge` gives the zero full-row mask and the
merge result. `successful_zero_clear_is_union` expresses the same
successor as the OR of the parent and exact landed sprite.
Under these premises and a live parent,
`successful_zero_clear_solid_column_predecessor` transfers a solid
successor column to solidity at the same parent index. It reuses
the indexed reader from `FloorBarrier`, which observes zero outside
the board. In addition, `successful_zero_clear_keeps_ceiling_column`
preserves the entire selected column whenever the parent is already
occupied there at row 19. It uses the actual landing support bound
and the accepted successor's ceiling. Thus preserving the top cell
of a cap is enough to preserve its precise hole mask.
`successful_zero_clear_keeps_isolated_gapped_cap` supplies that
fact for an actual zero-clear successor with row 19 occupied,
a gap at row `y` in 16–18 and no occupied neighbor cells above
`y`. Width fit follows from the successful outcome. The gapped
column equals its exact parent column, including every other
hole. The separate sprite-gap lemma handles cases where the
successor is filled at `y` but the landed sprite is absent there.
`packed_coverage_forces_only_column` combines packed row coverage
with the column list observation. If an upper row is occupied and
every other column misses a chosen lower row, the selected column
must supply that row. It applies once the two-cap predecessor
decomposition provides these absent-column premises.
`successful_zero_clear_keeps_cap_supported_by_packed_parent`
composes it with the short-strip obstruction and preserves the full
ceiling column in any matching successful zero-clear drop.

`u32_shrn_cell_index` reads a right-shifted column at index `r` by
reading its original bit at `r + shift`. The law includes zero
shift and indices outside the column word, where the bit reader
returns false.

`shape_sprite_rows_contiguous` checks that every packed physical
row of the canonical zero-shift sprite window contains at most one
occupied horizontal run. It covers the four lanes in rows 28–31 and
every piece and rotation. The predicate accepts an empty row and
rejects an occupied pair that straddles an empty lane.
`shape_sprite_row_contiguous_after_shift` carries that result
through any vertical shift and any natural row index. The proof
reads all four lanes at the same original row and uses the shared
packed-cell mask outside rows 28–31.

`canonical_sprite_column_geometry` checks the complementary
column properties on the zero-shift packed window. Its nonempty
columns form one interval. Each adjacent nonempty pair has a
nonzero bitwise intersection. Exactly one occupied column occurs
in the two vertical I selectors.

`shifted_packed_lane_below_parent_top` checks the scalar support
property using the exact encoded bottom, a live-height bound and
a shift no greater than the lane distance. The landed bit is zero
at every row below the old column height. The separate
`zero_lane_shifted_cell_false` law covers the empty lane at every
shift. The checked `landed_sprite_below_parent_column` law carries
the scalar result to the actual board and chosen physical column.
It verifies the canonical encoding, bounds the shared shift by
each lane's distance and follows the fixed-board window update.

`landed_sprite_no_short_ceiling_strip` forbids one specific
neighborhood of the landed tetromino. Its chosen column cannot
simultaneously occupy row 19, miss row `y` in 16–18, have no
cells above row 19, and have both adjacent sprite columns empty
above `y`. Outside the board, a neighbor is an empty column.
The proof covers every shift and every fitting horizontal placement.

The horizontal row laws use `Cells.row_at_most_one_run` for lists.
On four bits it agrees with the sprite predicate. Empty margins on
either side leave it unchanged, and keeping only a prefix preserves
a row with at most one occupied run.
`row_run_window_embedding` applies those laws to the board's actual
window update. `row_run_canonical_sprite_placement` combines that
embedding with the canonical sprite law across all shifts, rows and
column selectors.
For an accepted play from a live normalized parent,
`successful_draw_positive_clear_row_19_one_run` composes that result
with the positive-clear sprite attribution. The converse obstruction
`successful_draw_row_19_gap_implies_zero_lines` forces zero cleared
lines whenever the actual successor has a gap between occupied runs
in row 19.
The exact-pattern laws `row_two_cell_gap_not_contiguous` and
`successful_draw_row_19_two_cell_gap_implies_zero_lines` accept
two true cells separated by one or more false cells, with arbitrary
empty margins. The transition law takes equality with row 19 of the
actual successor as a premise.
The `two_caps_row_19_exact_shape` law supplies that equality from
two top cells at row 19 separated by at least one column. Each
ordinary column before, between or after the tops has height at
most 19. The segment lengths determine the zero margins and gap.

## The mathematical process

The game is an alternating, labelled transition system. A pre-draw state
is an exact board and bag mask. The environment supplies a piece label;
`Game.draw` either rejects it or produces a visible turn. The player then
supplies a rotation and column. An invalid action supplies no successful
edge, a top-out terminates play, and `Played` gives the exact next state and
a cleared-line count. Two raw pre-draw masks, zero and full, have the same
draw behavior on the same board by `draw_refills`.

A successful play is a path of these edges. Histories compose at a common
complete state by `markov_history_splice`. Their placement counts and
cleared-line counts add under composition by `process_trace_grade_adds`.
The successful-history validity and bag projection laws connect the
physical board and bag coordinates of the same path. The legal piece
language is recognized by the bag automaton. Board reachability also
requires the placement geometry of each edge. Reflection preserves the
transition relation when the board, piece, rotation, and column labels
are reflected together, as checked by `reflection_draw` and
`reflection_play`.

### Conservation and phase

Write `n` for successful placements, `r` for cleared rows, and `f` for
automatic refills. Write `c₀,c₁` for the endpoint cell counts and `m₀,m₁`
for the endpoint bag cardinalities. The two balances are

```text
c₁ + 10r = c₀ + 4n
n + m₁   = m₀ + 7f
```

The first comes from `game_history_conserves_cells`. The second comes from
`process_bag_balance` on the exact bag projection of the same path. A refill
counts when an accepted draw starts from zero, including a draw at the
beginning of a supplied trace, and exhaustion at the end does not count
another refill.

On successful paths from init these equations determine a phase from the
endpoint. Modulo five, `n ≡ 4c₁`. Modulo seven, `n ≡ -m₁`. The two
residues determine `n mod 35`, even when two histories reaching the same
state are unrelated. Thus the reachable state graph has 35 phase classes,
and every successful edge advances the phase by one modulo 35. The
checked law `process_exact_cycle_multiple_35`
directly proves that every successful exact state cycle has length
divisible by 35, including cycles that start partway through a bag. A
cycle of length 35 would consume five refills and clear fourteen rows.
The equations impose necessary conditions on paths. The raw full mask
at init is a special initial representation. At a later fresh boundary
the saved mask is zero, with equivalent next-draw behavior.

### The algebra of choices

For a target state predicate `X`, form a table with one row per legal
draw and one column per placement candidate for that draw. A cell is
true precisely when that placement yields a `Played` successor in `X`.
The target can be a symbolic predicate. `process_table_cpre_exact`
connects a list-membership instance to the existing predecessor check.

The player can force a successor in `X` when every row contains a true
cell. The environment can force a miss when some row is entirely false.
`process_choice_duality` proves that these Boolean answers are complements.
`process_choice_monotone` proves that preserving all successful cells
preserves the player's guarantee. The empty table has no legal draw and
passes vacuously. The safety operator applies to admitted states, where the
valid bag always supplies a draw.

On admitted states `A`, let `F(X) = A ∩ Pre(X)`. This monotone operator's
greatest fixed point is the winning region. The local closure and
positional safety laws justify why remaining inside such a region suffices.
The Boolean identities give the two quantifier orders behind the safety
and adversary arguments. The greatest-fixed-point characterization is a
mathematical consequence of those orders and the finite game, and can be
used without running the iteration.
[Standard safety-game result](https://www.react.uni-saarland.de/teaching/infinite-games-16/lecture-notes.pdf)

The [process examples](Examples/Process.bend), reached through the process
check entry, check two ways that reasoning
about targets can fail. From init, a target that keeps O and one that
consumes O each omit a legal first draw. Their union covers every first draw.
With only O available, the player can hit either of two disjoint targets
separately, even though their intersection is empty. The current piece
is chosen before the player responds, so whole-target operations cannot
generally be substituted for local move choices.

### Reusing an inverse after target additions

For any fixed envelope, let the backward layer for a remaining bag
contain states that can force a placement into the previous layer
after every legal reveal. If the terminal bank only gains boards, all
old winning states remain winning.

A newly winning state must reach at least one newly winning child.
If every reveal could already reach an old winning child, the state
would already have belonged to the old layer. Generate candidate
parents by reversing only the new children. For each candidate, check
each legal reveal against either its new child support or the complete
old layer. Drop previously admitted parents before passing the
additions to the next layer. This computes the union with the archived
inverse without repeating the old reverse expansions.

Reuse requires complete archived layers from the same rules and
starting bank. Changing the envelope, bag transition, or canonical move
semantics also changes the inverse. The case evidence and measured costs
are recorded in [Status](STATUS.md).

### Finite horizons and their limit

Let `S₀ = A` and `Sₙ₊₁ = F(Sₙ)`. `Process.survives` evaluates these
predicates. The horizon law checks exact agreement with the choice table,
and the prefix law checks `Sₙ₊₁ ⊆ Sₙ`. The adversary's defeat test is its
exact complement. From an admitted losing state at positive depth, there
is a legal draw for which every reply either fails outright or lands in a
state that loses at a smaller horizon. Consequently the first failed
horizon serves as a mathematical rank for a positional adversary.
Writing this rank as `r(s)`, with `0` outside the arena or for a failed
placement and `∞` when every horizon passes, gives
`r(s) = 1 + min_draw max_reply r(successor)` on admitted states. Taking
the least horizon that fails the exact step equation gives this identity.
The equation and boundary values determine the rank uniquely. The test
`r(s) > n` agrees with `Sₙ` by induction on `n`, and all such tests together
distinguish the extended natural numbers. This gives a canonical exact
value for the game.

For a fixed legal draw, if every candidate has a finite failure depth,
take their maximum. The prefix law makes all those failures persist to
that common depth. `choice_uniform_reply_cutoff` checks this argument on
any finite list of replies, and `choice_uniform_draw_cutoff` lifts it to
the full hard-drop catalogue at an actual state. The adversary gets one
more turn to make the specified draw. The [checked shaft example](Examples/Choice.bend)
survives one turn and loses within two because O can be drawn after refill.
The example is stated on an admitted board.

Mathematically, the same finiteness argument shows that `Pre` preserves
intersections of descending sequences of targets. Fix a legal draw. If no
reply reaches the intersection, each successful reply leaves some target
in the sequence. At the largest of those stages all replies have failed.
Thus a draw with a reply into every stage has one reply into their entire
intersection. The reverse inclusion follows from monotonicity. This gives
an existence argument for the infinite game using only finite branching at
each turn. For `W = ⋂ₙ Sₙ`, it implies `F(W) = ⋂ₙ Sₙ₊₁ = W`. Every safety
invariant is contained in every `Sₙ`, so `W` is the greatest one. On `W`
one can fix a single preserving reply per visible turn. The Bend cutoff
laws check the finite-refutation step of the argument from supplied finite
miss proofs. The intersection argument uses classical logic to infer such
misses from exclusion from an infinite intersection. Finiteness of the
reply list matters. An infinite row could offer one move that lasts `k`
turns for every `k`, with no move that lasts forever.

### Certified move selection

The reduced action catalog preserves the complete successful outcome,
including the bag and cleared-line count. Every reduced action also
belongs to the full catalog. The resulting existential reply test is
equal for any predicate on the successor. The short-circuit
[Tetris/Safety.bend](Tetris/Safety.bend) evaluator agrees at every
depth with the original full-catalog evaluator under canonical admission.
An optional admission predicate defines a separate restricted arena.
For example, the four-row, two-hole benchmark checks settled boards after
clears. Exiting that arena is a failure of the restricted guarantee.

At a visible turn, count future successful placements after the selected
drop. If a move passes depth H and each rival fails at depth H + 1, no
rival can guarantee more. A rival may tie at H. The independent root
check verifies the result against the complete reduced catalog. The search
accepts a depth hint, tests it, and refines the surviving and refuted ends
of the interval as needed. A move reaching the caller's ceiling has a
lower bound there. A move verified to enter a checked closed family
under canonical admission passes every finite horizon and is already
optimal for survival. This route requires a concrete closed family.

A simulation can transfer survival between different states when its
local proof transports the actual AND/OR choice trees, keeps successor
states related, and preserves admission. Exhausted and full masks have
equal values on the same board when the arena admits both representations.
Reflection preserves every finite survival bound when admission is
symmetric. The proof pairs the draw labels and successful placements,
with their exact successors and line counts. The checked ceiling
examples in [Safety.bend](Examples/Safety.bend) refute both directions
of a rule based only on occupied-cell inclusion. Additional cells may
block the only available placement or enable a line clear that saves it.

To reproduce the four-row, two-hole opening comparison, run the
following commands from this directory. The columns are the first
piece, guaranteed future placements, whether the ceiling was reached,
and how many root placement-horizon queries ran. The final command
replays the S-first placement certificate and prints its horizon
and whether the full checker accepts it.

```sh
make safety-probe
../artifacts/safety-proof/probe exhaustive 10
../artifacts/safety-proof/probe bounded 10 9
../artifacts/safety-proof/probe orbit 10
../artifacts/safety-proof/probe verify-s
```

### The 35-turn safety operator

On the graph reachable from init, write `Rᵢ` for its phase-`i` states. A
successful move takes `Rᵢ` to `Rᵢ₊₁ mod 35`. For targets in `Rᵢ₊₁`, let
`Preᵢ` be the restriction of `Pre` to starts in `Rᵢ`. The 35-turn operator
`Q = Pre₀ ∘ Pre₁ ∘ … ∘ Pre₃₄` maps subsets of `R₀` to subsets of `R₀`.
The full safety theorem is equivalent to finding `K ⊆ R₀` with
`init ∈ K ⊆ Q(K)`. To lift such a `K`, form the other 34 layers by
working backwards from `K` through `Pre₃₄` down to `Pre₁`. Each layer has
a reply into the next for every draw. The phase is already in the state,
so these local replies give a positional policy. Conversely, intersect
the winning region with `R₀` to get such a `K`. This mathematical reduction
puts the earlier 35-turn arithmetic to work without requiring a return to
empty or to a specified height.

[PhasePolicy](Tetris/PhasePolicy.bend) checks an executable cycle
of 35 policy layers. Each layer uses the existing reflected-shard
checker with the next layer as its destination. The final layer uses
the first layer as its destination. Its selector uses the current
layer and visible turn. The proof covers arbitrary finite legal
prefixes starting at the anchor and also composes with a checked
entry plan from the actual empty board. The phase counter is determined
by elapsed successful draws. The conservation result above also
identifies it from reachable states when the initial offset is fixed.
A concrete inhabited cycle with guaranteed entry remains open.

### Exact elimination inside a boundary catalog

[PhaseSearch](Tetris/PhaseSearch.bend) computes whether each listed state
can force a return to the current family in exactly the selected number
of placements. All intermediate states must satisfy canonical admission
and the supplied envelope. It filters out failures and repeats. The
laws show that every closed subfamily is preserved, that the output
remains within the starting catalog, and that a catalog of N records
stabilizes by pass N plus one. A stable result is the largest closed
subfamily of the supplied catalog. The 35-step search specializes this
construction to one complete phase cycle.

An empty result rules out every inhabited closed subfamily contained in
the catalog. A claim about the entire envelope additionally needs a
coverage proof for its boundary catalog. A failed entry query for the
largest family also rules out entry to any of its subfamilies at that
same exact deadline. An entry claim over multiple deadlines requires
the corresponding coverage of those deadlines.

### Fixed-suffix refutations and handoff deficit

[SafetySuffix](Tetris/SafetySuffix.bend) gives the player all the future
labels in a fixed suffix and tries every necessary placement. If the
suffix has no successful path, online survival fails at that horizon.
An absent reveal produces an inconclusive result, so an illegal
sequence cannot create a false refutation.

[BagSurvival](Proofs/BagSurvivalLaws.bend) transfers a finite exact
survival result on the same board from a larger remaining bag to a
subset. The horizon is at most the number of pieces in the smaller
bag, and the arena must preserve admission when switching between
the two masks on the same board. Board-only envelopes satisfy this
condition. Live replies use the same placements in both runs. Once
the smaller bag refills, it can expose pieces outside the larger
run's remaining mask.

The overhang deficit counts the empty cells in every row that has a cell
above a hole in its column. A successful drop can reduce it by at most
four. Over seven successful drops the endpoint therefore retains at
least the starting deficit minus 28, floored at zero. A clean endpoint
has zero deficit, so a starting deficit above 28 excludes every clean
destination. The theorem applies to any legal ordering and does not
require those seven drops to start at a bag boundary.

The [buried-gap laws](Proofs/HandoffBarrierLaws.bend) track one
vacant cell under an occupied cell in its column. A hard drop leaves
the vacancy empty, so a line through it cannot clear on that drop.
Other cleared rows can move the hole down by their count below its
original row. A floor gap immediately under a cell also persists
through any history of successful placements with zero clears.

The archived six-anchor obstruction has a separate
[reveal-overlap audit](scripts/audit-anchor-reveals.py). Its inputs
are the complete Bend and Rust reverse-layer directories. It
compares their retained sets and groups the Bend five-draw inverse
records by physical source board to count which of the possible
next reveals still admit a continuation into the target.

Run the controls from this directory.

```sh
make renewal-bounds
../artifacts/safety-proof/suffix-probe fixed
../artifacts/safety-proof/suffix-probe adaptive
../artifacts/safety-proof/handoff-budget BOARD_FILE TARGET_DEFICIT_CAP START_RESIDUE
```

The suffix probe reports tested moves and refutations. The handoff audit
reports accepted records, invalid records, pruned records and maximum
deficit. Its input is two little-endian U32 values per board, each
packing five six-bit columns in its low 30 bits. It checks the six-row,
two-hole starting envelope and the requested starting occupancy residue.

### Ranked loss and ranked recovery

A loss rank is an upper bound on the number of additional draws an
adversary needs. A positive rank records one available piece. Every
admitted player reply must reach a state with strictly lower rank.
Top-out and placements that leave the query's envelope terminate
the branch. The [loss laws](Proofs/LossRankLaws.bend) connect this
local condition to the exact finite-horizon operator.

The Rust search is a canonical-engine cross-check and certificate
producer. It uses the complete board plus bag membership, with an
exhausted bag normalized to a full bag before the next reveal.
A bounded search can report unknown. The Bend replay regenerates
the draw and all representative placements independently, requires
a lower verified rank for each admitted successor, and requires the
actual initial state to be covered within the advertised horizon.
The text certificate puts smaller ranks first. Each row stores a
bag mask, rank, piece index and ten column words.

```sh
make boundary-proofs
out=../artifacts/boundary-proofs
"$out/horizon-rust" search 4 11 1000000 "$out/loss-4-11.txt"
"$out/loss-bend" "$out/loss-4-11.txt"
"$out/horizon-rust" verify "$out/loss-4-11.txt"
"$out/horizon" 4 11
make boundary-bridge
```

The separate [recovery law](Proofs/RecoveryRankLaws.bend) reverses the
local choice. For every available reveal the player picks one legal
move to a safe state with lower rank, until reaching an admitted
target. The target can be a bag boundary, and the arrival time may
vary by branch. This gives a bounded entry proof. The positive-return law
checks a first move before applying recovery, so a target member
needs a real route back. The existing [return bank](Tetris/ReturnBank.bend)
has separate closure and empty-board entry obligations.

[ReturnBranches](Proofs/ReturnBranches.bend) assembles a return-bank
row from one checked response per reveal. A response is accepted if
the piece is unavailable or if its move reaches the recorded state
and its continuation reaches the target. The
[infinite-play theorem](Proofs/InfinitePlay.bend) uses a seven-draw entry program
from the new game. The [two-state composition law](Proofs/ReturnGraft.bend)
requires one continuation from each possible exhausted-bag state into a
common bank. The states that comprise the bank require positive-length
return programs. The
[checked status](STATUS.md#return-branches-for-the-infinite-play-proof)
records the candidate handoffs and their coverage. The [two-endpoint
opening](Proofs/BagOpening.bend) specifies all placements directly.
The concrete `first_bag_entry` supplies the entry premise of
`opening_two_returns_suffice`. Each remaining premise provides legal replies
for the first reveal and a checked continuation to either of the two states.
The standalone module passes the independent BendTT check with
`./scripts/check.sh Proofs/OpeningReturn.bend --verdict`.
[Two-return law](Proofs/OpeningReturn.bend)

Run `make verify-bag-opening` in `proofs-bend` to check the complete
entry by reduction with the extended CPU budget.

### Return periods and mirrored replies

At two exhausted-bag boundaries with the same number of occupied cells,
any successful history has 35 times some whole number of placements and
14 times that same number of line clears. A positive return between the two 18-cell opening boards must
therefore last at least five bags. This holds for a return to the same
board and for a switch between the boards. A core containing boards with
different populations can accept intermediate handoffs. See the
[period theorem](Proofs/BoundaryReturnPeriod.bend) and its
[opening specialization](Examples/BoundaryReturnPeriod.bend).

If a target accepts the mirror of every state it accepts, a checked
positive return can be reflected to obtain a return from the mirrored
source. Reflection also exchanges S with Z and L with J. At a state
equal to its own reflection, five replies cover all seven reveals.
The two opening boards each reflect outside their pair. Their two
continuations therefore require separate evidence unless a stronger
relation is established. See the [reflection laws](Proofs/ReturnSymmetry.bend)
and [example](Examples/ReturnSymmetry.bend).

For a finite handoff, test removing one candidate destination and allow
all sources to choose their moves again. A failed source rules out every
subset of the reduced target under the same rules and horizon. Once each
single deletion fails, the remaining set is inclusion-minimal. Choosing
from different destinations can still give a smaller target. See the
[subset law](Proofs/PhaseSearchLaws.bend) and the [53-board second-bag
handoff](STATUS.md#two-endpoints-after-the-first-bag).

### The frontier gate

The open theorem is kept in one file,
[Proofs/InfinitePlay.bend](Proofs/InfinitePlay.bend), which is the only Bend
file allowed to contain `?TODO`. Each hole is one open leaf of the
[obligation tree](OBLIGATIONS.md#obligation-tree). Reductions are ordinary
hole-free laws that the frontier file applies to its holes.

```sh
make frontier-only   # lock, hole placement, hole count, frontier check
make frontier        # the same after the full `make check`
```

[scripts/frontier-digest.sh](scripts/frontier-digest.sh) hashes every file
in the import closure of `Tetris/ReturnBank.bend` and the text of the root
claim. [frontier.lock](frontier.lock) stores the result and the gate fails
if either differs. [scripts/check-frontier.sh](scripts/check-frontier.sh)
then requires that holes occur only in the frontier file, that no file
imports it, and that the checker output is exactly `Error: N TODOs found.`
for the N open leaves. A type error replaces that line in the checker's
output, so an exact match means the file is correct apart from its holes.
With no open leaves the file must print `ALL PROOFS CHECK`. `make
frontier-lock` rewrites the lock and is for setup only.

### The upstream proof cache (not a gate)

The pinned compiler tree ships `tools/bend-cache`: `--check-only` that
skips a definition when nothing its check read has changed since a run
in which it passed. Run from `proofs-bend/`:

```sh
T=../artifacts/toolchains/bend2
BEND_NO_TELEMETRY=1 bun --no-env-file --config=scripts/bunfig.toml --no-install \
  $T/tools/bend-cache/src/cache.ts FILE.bend --cache CACHE.json --bend $T/bend2 --stats
```

It prints what the plain check prints and, with `--stats`, how many
definitions were checked and skipped. Give `--cache` a file under
`artifacts/`; the default is in the home directory. Upstream's own
note applies: a skip is the cache's judgment, not the checker's, so
`make check` and `make frontier` do not use it and a pass through the
cache is never reported as a pass of the gate.

Two benchmark sets use it (measurements, not proofs):

| Script | What it does |
|---|---|
| `scripts/cache-scale/run.sh` | Generates synthetic parts and joining files with `gen.py`, checks parts in separate processes (`warm.sh`, through wrapper files `CheckK.bend`), merges cache files (`merge.py`) and times the joining runs (`cached.sh FILE CACHE [CPU_SECONDS]` prints status, times, peak memory and checked/skipped counts). `CACHE_OUT` sets the output directory (default `artifacts/worker-1/cache-scale`); about 25 CPU-minutes. `lit.py` builds a large shared set literal. |
| `scripts/plan-bench/run.sh` | Samples 64 boards of a family file (`FAMILY`, default the 2,332,887-board family), finds a fixed plan for each with `plan_find.c`, generates Bend files from `PlanCheck.bend.txt` with `gen.py` and times them with `scripts/model-bench/measure.sh`. `PLAN_OUT` (default `artifacts/worker-1/plan-bench`) must be three levels below the repository root; about 3 CPU-minutes. `f1` files hold fixed plans, `f2` files general hints. |

### Closed boundary families

`Tetris/BoundaryFamily.bend` defines the check and
`Proofs/BoundaryFamily.bend` its meaning.

```
F.wins(~cands, ~mem, depth, state)   # Bool
  depth 0   : state is valid, its bag is exhausted, mem(board)
  depth 1+n : state is valid and every available piece has a move in
              cands(turn) whose play succeeds and whose successor wins n
F.closed(~cands, ~mem, boards)       # every board wins 7 from State{board, 0}
```

`cands` and `mem` are template parameters, so a caller passes closed
terms such as top-level definitions. Any `cands` is sound: it only limits
which moves are tried, in order. `mem` needs the `Covers` premise, that a
positive test implies `P.member` of the exhausted-bag state in
`boundary_states(boards)`. A family is a witness for the standard game;
height or hole limits used while searching for one are not part of any
statement. The frontier file instantiates `cands` with `F.every_move` and
`mem` with `Boards.has(family(), ·)`.

### Searching for a closed family

```sh
./scripts/run-family-search.sh walk   NAME H K MID BEAM BUDGET STRICT WIDTH SECONDS
./scripts/run-family-search.sh prune  NAME H K MID BEAM BUDGET WIDTH SECONDS
./scripts/run-family-search.sh replay NAME
```

Further modes: `prune ... all` seeds from every board of `walk.txt`,
`sample NAME SEED H K MID BEAM BUDGET WIDTH N RNG` estimates first-round
survival, `bench` measures throughput, and
`grow NAME H K MID BEAM BUDGET CAP fifo|cost WIDTH SECONDS` grows a
family by minimal additions and checkpoints to `grow.txt`.
`plan NAME MID BEAM BUDGET LANE WIDTH IN N RNG [H K]` measures how few
end boards a per-root bag plan needs, and `grow-plan` is `grow` with that
plan search tried first. The script header lists every argument.
`probe ... guided|plain` measures end boards per root for the plan-guided
or plain step, and `grow-guided` grows a family with the guided step.
`./scripts/run-family-prune-parallel.sh NAME H K MID BEAM BUDGET SHARDS SECONDS`
runs a prune as rounds of shard processes and resumes from the last
completed round.

Set `FAMILY_KINDS` to a 7-bit mask (O=1, I=2, S=4, Z=8, T=16, L=32, J=64;
default 127) to search a sub-bag game in which every bag holds exactly
those kinds; `replay` stays seven-kind only. The finders (`plan`,
`plan-tree`, `layer`, `walk`) do not find the known small families of
{O,S,Z} and {S,L}, so a negative result from them is not evidence that
no small family exists; an exact `prune` of a given seed is sound.

`BEAM` given as `wB` widens the beam in stages 1, 2, 4, … up to `B`
(`w0`: all placements) and returns the first win; `MID` given as `M/I`
also limits holes inside a bag to `I`. With `w0` and `M/I`, a
`finished_lost` root is an exact loss for that placement class; an
`out_of_budget` root is unknown. With a plain number, the search is depth-first and is not monotone in `BEAM`: under one
budget a wider beam can win fewer roots. Compare beams only with budgets
that no root exhausts. `K` limits end boards only; placements inside a
bag are limited by `MID` alone.

`H` and `K` are the acceptance height and hole limits for a new boundary
board, `MID` the highest board entered inside a bag, `BEAM` the ranked
placements tried per reveal before the last piece (zero means all),
`BUDGET` the memo misses allowed per root and `WIDTH` the roots searched
in parallel. Each run is one resumable slice under a wall, CPU and memory
watchdog. Set `FAMILY_DIR` for the checkpoint directory, `FAMILY_THREADS`
for native threads and `FAMILY_RSS_MB` for the memory limit. `walk.txt`
holds every known board with its status, `prune.txt` the pruning state,
and `family.txt` a fixed point when one is reached. `replay` re-decides
`closed` and `entry` for `family.txt` from the game alone. A family is
evidence for F1 to F3 only after that replay accepts it; a proof still
needs the checker to evaluate `F.closed` and `F.wins`.

### Board sets for family membership

`Tetris/BoardSet.bend` gives `empty`, `insert`, `has`, `boards`,
`from_list` and `size` on the `BoardSet` trie. `boards(set)` lists every
stored board and `Tetris/BoundaryStates.bend` maps a board list to its
exhausted-bag states. `Proofs/BoardSet.bend` states `has_sound` in exactly
the shape a closed-family law needs for its board test:

```
{S.has(set, board) == True{} : Bool} ->
{P.member(G.State{board, 0}, B.boundary_states(S.boards(set))) == True{} : Bool}
```

Use `S.has` as the test that runs and `has_sound` as the proof that it
implies the linear membership in the frozen return target.

### The chain of links

`Tetris/Chain.bend` holds `layer0()` and `layer1()` as literal board
sets; add later layers there. `Proofs/ChainLink0.bend` proves `link0`
from the table in `Proofs/ChainLink0Table.bend`, with `handoff_intro`.
`Proofs/Chain.bend` has `handoff_elim`, `relabel`, `link0_widened`,
`chain_from_link0(~later, tail)`, `link0_mirrored` and
`mirrored_chain_from_link0(~later, tail)`, the law the frontier applies.
`Tetris/MirrorLayers.bend` (alias `ML`) has `either_side`, `mirror_boards`,
`all_boards` and `handoffs`; `Proofs/MirrorLayers.bend` has
`wins_every_move_mirror`, `closed_mirror`, `handoffs_cons`,
`handoff_widen` and `mirrored_layers_play_forever`. A link proven into one
named layer enters the frontier form through `handoff_widen`.

`Proofs/ChainLink1.bend` proves `link1` into `Chain.layer2()` up to
mirror; `link1_mirrored` and `mirrored_chain_from_link1(~later, tail)` in
`Proofs/Chain.bend` are the forms for a frontier that starts after link 1.
List link proofs and the chain file in `CHAIN_ENTRIES` in the Makefile,
not `ENTRIES`: `make check` runs them through `scripts/check-chain.sh`
under the heavy budget.

`./scripts/run-family-search.sh layer NAME H K MID BEAM BUDGET CAP PMID PBEAM PBUDGET LANE TRIES WIDTH ROOTS EARLIER SECONDS`
builds the next layer from the boards in `ROOTS`, reusing `EARLIER`, and
writes `layer.txt` and `table.txt`. It checks the time only between
batches, so `SECONDS` must leave room for one batch.

`./scripts/run-family-search.sh plan-tree NAME TH TK TB MID PBEAM PBUDGET LANE MS DS BUDGET WIDTH IN N RNG ROUNDS RN SECONDS`
searches for trees of fixed-placement plans that return to the class
(height ≤ TH, holes ≤ TK, bumpiness ≤ TB) within the depths `DS`, with the
plan widths `MS`; it prints one `PT_PASS` line per width and depth.

To prove a further link: run
`./scripts/run-family-search.sh table NAME H K MID BEAM BUDGET WIDTH ROOTS LANDING [PLANS PMID]`
to write `table.txt` (a verdict row per root and the winning strategy as
state, piece, move, successor rows), turn it into a literal with
`scripts/gen-strategy-table.py table` (and `boards` for a board-set
literal), prove `T.check` and `T.roots` by `{==}`, then apply
`table_closed`, `closed_every_move` and `handoff_intro` as `link0` does.
Keep layers abstract in every step that mentions `F.closed`.

### Verifying the seven-piece family

The witness uses **bag boundaries**. At a boundary the board is known and
all seven pieces are available. A record branches on the current draw, picks
one hard drop and then branches on the remaining possible draws. The next
bag starts at a covered boundary. No decision reads a future draw. The
strategy may remember its boundary and its path through the current record.
The game uses all 20 rows with clear-before-loss. Solid columns of height at
most six are a restriction on these boundary boards only.

#### Run the verified checker

Use the current checkout and the pinned toolchain. Set `FAMILY_RUN` to the
`artifacts/certificate/run` directory of the saved or extracted witness.
The ZIP preserves older source and evidence. Only its data is needed here.
From `proofs-bend/` on macOS, run

```sh
dir=../artifacts/certificate/run
make verify-family-witness FAMILY_RUN="$dir"
```

The first stage, `make verify-family-certificate`, checks the proofs in
BendTT and tests the move catalog. It works without any strategy files.
The combined reader proof imports the protocol and replay proofs. Its
standalone `--roof-physical` budget allows 1,200 CPU seconds and 1,500 wall
seconds. The routine suite still checks each entry under its usual limit.
The second stage, `scripts/family-certificate.sh verify "$dir"`, compiles
fresh Bend and Rust checkers and reads the supplied witness in place.
It checks the pinned family digest and the pinned inventory of root lists
and streams, then checks all 94 listed files. For a regenerated strategy
whose record order may differ, use [the generation workflow](#reproduce-the-replay).

The command prints the new directory under `artifacts/family-verification.*`.
Keep its `logs/` directory for review. Both processes must exit successfully.
Expect `RUST_FULL_OK`, `BEND_FULL_OK` and `FAMILY_REPLAY_OK receipts=47`.
The last line means the 47 per-file counts and digests match, in order.
A receipt for one file only describes that file. If witness integrity or
either verification fails, the command fails. A timeout is inconclusive.

#### Preserve the frozen witness

For the saved ZIP, compare its digest with [STATUS](STATUS.md#evidence-and-reproduction).
The following integrity check reads every member without unpacking or
running any archived code. It needs only the current checkout and the ZIP.
Follow the [archive README](scripts/family-bundle/README.md) to extract
and replay the strategy without rerunning the search.

```sh
cert=../artifacts/certificate
zip="$cert/tetris-atlas-7bag-v1.zip"
python3 -I -B scripts/family-bundle/bundle.py check "$zip"
```

To build a new copy, use the **original** evidence directory.
Run these commands from `proofs-bend/` in a checkout containing the verified
source revision and the saved `run/`, `entry-zero/` and evidence files. The
[packer](scripts/family-bundle/bundle.py) uses Python 3.9+ and Git.
The output path must be new. Reserve space for both the ZIP and a fresh
extraction.

```sh
python3 -I -B scripts/family-bundle/test_bundle.py
python3 -I -B scripts/family-bundle/bundle.py pack "$cert" ../artifacts/new-copy.zip
```

Both `pack` and `check` print the SHA-256 of the complete archive on success. Record
that digest separately. The manifest identifies individual streams and their
root lists. Before decompression, the checker pins the member paths, Unix
modes and uncompressed sizes. It also pins the input inventory, with one
`<lowercase SHA-256>  <relative path>\n` record for each input sorted by
path relative to the top-level directory. It includes the sources exported
from Git, the frozen data and the historical evidence. The generated
`README.md`, `manifest.json` and `SHA256SUMS` are checked separately. Different
DEFLATE implementations can change the outer ZIP digest without changing
the input inventory.

The packer reads the ZIP back before publishing and never replaces an
existing archive. The archive contains ordinary files, including a real copy
of the family when the input is a symlink. It intentionally excludes other
files in the research directory. Changed witnesses or regenerated receipts
require independent review and their own pin. The transport checks do not
execute any proof or strategy.

#### Check a pair of starts and the family reduction

Use the current proof checkout for this extension. The archived source
predates it. Run from `proofs-bend/` with Python 3.10+ and the pinned
Bend compiler. Set `cert` to the original or extracted `artifacts/certificate`
directory. The output directory must be new. Generation reads the family
and two records. It leaves the witness unchanged.

```sh
export BUN_JSC_numberOfGCMarkers=1
out=../artifacts/certificate/shards
python3 -I -B scripts/family-bundle/shards.py "$cert/run" "$out"
./scripts/check.sh Proofs/FamilyShardCover.bend --verdict --roof-physical
./scripts/check.sh "$out/Pair.bend" --verdict --roof-physical
./scripts/check.sh "$out/FromShards.bend" --verdict --roof-physical
```

The [generator](scripts/family-bundle/shards.py) emits the same opening
and diagram as the [first-bag export](#isolating-the-first-bag).
`Later.bend` proves a second record from a landing of that opening.
`Pair.bend` uses [the two-start example](Examples/FamilyShardPair.bend)
to join the records against **one** landing predicate. It checks the empty
board directly, the second board through reflection, and a missing key.
Both starts use exact ten-column equality. The hash only selects a bucket.

`FromShards.bend` imports the original conditional proof independently of
the pair. Its `survive` and `zero` definitions take the same start trie,
proof of winning records (`Ready`) and proof of complete coverage
(`Covers`). A different representative orientation is allowed for each
lookup. These two arguments are still required after a successful verdict.
The [proof obligations](OBLIGATIONS.md#obligation-tree) describe their scope.

#### Reproduce the replay

Use the pinned Bend compiler and Rust toolchain. Run from `proofs-bend/` on
macOS. Use a new directory under `artifacts/` and the frozen family described
in [STATUS](STATUS.md#seven-piece-family-certificate). The source is a text
file of ten decimal column masks per line with bit zero at the floor.
The command checks its SHA-256 before generating any strategy records.

If the frozen text is unavailable, the original search universe can be
reconstructed from the source. This is a long search. Use a fresh output
directory and repeat the prune command after a saved `PRUNE_CUT`. Wait
for `PRUNE_FIXED_POINT live=4628646 root=in H=20 K=127` and check the
family hash against [STATUS](STATUS.md#seven-piece-family-certificate).
The plain rounds below recompute every survivor. The discovery run used
[faster equivalent rounds](STATUS.md#a-closed-family-for-the-seven-kinds-4628646-hole-free-boards-up-to-height-6).

```sh
search=../artifacts/family-search
mkdir -p "$search"
cc -O3 -march=native -std=c11 -pthread search-c/symbolic.c -o "$search/symbolic"
"$search/symbolic" prune -H 20 -k 127 -u sky:6,even -y 1 -e 0 -t 3 -M 4 -s 10800 -o "$search"
shasum -a 256 "$search/family.txt"
```

For replay, use the existing family file or the regenerated one.

```sh
dir=../artifacts/family-replay
family=../artifacts/certificate/frozen.txt
if [ ! -f "$family" ]; then family=../artifacts/director/witness/sky6e-k127-family.txt; fi
if [ ! -f "$family" ]; then family=../artifacts/family-search/family.txt; fi
scripts/family-certificate.sh prepare "$dir" "$family"
scripts/family-certificate.sh controls "$dir"
scripts/family-certificate.sh emit "$dir" 0 46
scripts/family-certificate.sh check "$dir"
make verify-family-certificate
```

`prepare` copies the input, splits lexicographic reflection representatives
into 47 chunks and builds the tools. Use `build "$dir"` after source changes.
`emit` accepts an inclusive chunk range and replays each chunk with Rust
before publishing it. Runs can resume from completed files. Leave room for
the streams, a partial chunk and the free-space reserve. Thread scheduling
can change record order, so compare receipts for the same bytes. The
producer makes no claim about a missing or failed chunk.

`check` verifies the chunk hashes and runs both full verifiers. Require
successful exits, `RUST_FULL_OK`, `BEND_FULL_OK` and 47 matching receipts.
The per-file digests help spot implementation differences. They cannot
establish membership, coverage or a formal correspondence between engines.
`controls` checks a positive example, damaged streams, incomplete or repeated
input and removal of a nonempty representative. It requires explicit
rejection diagnostics. Resource exhaustion is inconclusive.

#### Isolating the first bag

After generating the first chunk, use a fresh output directory. The
[opening generator](scripts/gen-family-opening.py) extracts the record for
the empty board, follows all 5,040 permutations and checks the resulting
boards against the frozen family. It also exports the family as a Bend
decision diagram, sharing identical suffixes. The same record can be
replayed separately.

```sh
entry=../artifacts/family-opening
python3 -I -B scripts/gen-family-opening.py "$dir" "$entry"
"$dir/replay" "$dir/family.txt" "$entry/empty.txt" "$entry/empty.bin"
"$dir/bend-stream" "$dir/family.txt" "$entry/empty.txt" "$entry/empty.bin" +RTS --threads 1 --gpu off
BUN_JSC_numberOfGCMarkers=1 ./scripts/bend "$entry/Closure.bend" --verdict
```

The final command checks the following three generated modules together.

- `Boundary.bend` rejects columns with a hole or with height above six.
  The seven-way branches test column heights in a fixed order. A path
  must end at an accepting leaf after exactly ten tests. The full family
  admits either orientation. This restriction applies only at refills.
- `Opening.bend` spells out each intermediate board and remaining bag.
  Each move has a [play equation](Proofs/FamilyDraw.bend) and a proof of
  its successor. Shared states reuse proofs. All legal reveals have a
  reply. Each final board passes the full family test. Run this file
  alone with `--verdict` to check only entry from `Game.init()`.
- `Closure.bend` combines that entry with the
  [reflection reduction](Proofs/FamilyRepresentative.bend). The resulting
  theorem has one premise. There must be no admitted representative
  whose seven-draw online game fails to reach the full family. The
  kernel checks the implication. The native replays address its premise
  computationally. `frozen_boundary_suffices` derives infinite play and
  `frozen_policy_zero` derives zero first-loss count at every offset
  for a single rule, each from that same premise.

The diagram selects the first of each mirror pair in its own column
order. Stream headers use left-to-right order. Compare the two sets
after including reflections. The orientation chosen for a pair may differ.
The kernel sees the literal diagram and the opening, independently of
the file reader and the external text.

#### What is certified

| Stage | Definition and contract |
| --- | --- |
| Read the family and frames | [FamilyInput](Tetris/FamilyInput.bend) checks the decimal board fields, frame lengths, mirror pairs and per-file counts. A failed inventory stays failed. |
| Decode and play | [FamilyStream](Tetris/FamilyStream.bend) interprets a move byte as footprint rank in the high nibble and column in the low nibble. Rank orders the distinct bottom-first 4×4 masks numerically. The verifier calls the ordinary Bend draw and play functions. |
| Check a record | [FamilyStream proofs](Proofs/FamilyStream.bend) show that a complete live walk proves a one-bag win. Only exact completed subgames with the same board, remaining bag and depth can be reused. A hash collision cannot supply a win. |
| Accumulate starts | [FamilyCertificate](Tetris/FamilyCertificate.bend) inserts the starting board only after replay consumes all moves. [FamilyInsert](Proofs/FamilyInsert.bend) proves this preserves every prior shard obligation. A file boundary resets diagnostic counters only. |
| Cover landings | [FamilyDomain](Proofs/FamilyDomain.bend) proves that every admitted key has ten columns in `{0,1,3,7,15,31,63}`. [FamilyCoverage](Proofs/FamilyCoverage.bend) proves that the scan covers every possible lookup hit, even if two keys were to collide. It consults the full board trie and its reflection. |
| Compose forever | [mirrored_streams_play_forever](Proofs/FamilyCertificate.bend) turns one successful pure check at depth seven and width ten into `Branches.InfinitePlay()`. It derives entry by finding empty in the accepted trie. The conclusion quantifies over all legal finite prefixes from `Game.init()`. |
| Extract a fixed policy | [mirrored_streams_zero](Proofs/FamilyPolicyCertificate.bend) uses the same hypothesis to show that a [visible-turn selector](Proofs/FamilyPolicy.bend) has zero first-loss count at every offset. Only the boundary set and the current turn are needed. |
| Independently replay | [ReplayFamily.rs](Examples/ReplayFamily.rs) uses `tetris-game` to perform each selected hard drop and its reflection. It checks post-clear boards, bag consumption, line counts, loss and membership of both endpoints. Every reflection orbit must be consumed once, including the empty board. |

The [file reader](Examples/RunFamilyStream.bend) reads little-endian records.
Each contains byte `R`, ten 32-bit column masks, a 64-bit payload length
and up to 13,699 move bytes. The final `Z` and 64-bit record count must
end the file. For each new subgame read one move for each legal draw
in I, J, L, O, S, T, Z order, recursively consuming that move's descendants
before the next draw. A previously completed subgame uses no more bytes.
A root starts with fresh memoization and an exhausted mask, which refills
on draw. The actual empty game starts with a full bag. The existing entry
proof relates these two ways of starting a bag.

#### From the byte stream to the theorem

The [file reader](Examples/RunFamilyStream.bend) supplies one line or
one frame at a time. It holds an opaque state across calls, including
across files. The pure [verifier](Tetris/FamilyVerifier.bend) returns a
notice for printing or stopping. Only `close` can return `Verified`.
The mathematical specification `check` uses the same `row`, `full`,
`push` and `close` functions. The logical lists cost no runtime storage.

```text
family lines ── row ── full ──────────────────────────────┐
                                                         ▼
R or Z header and payload ── push ── inventory and replay state
                              ▲                          │
                              └──── next frame ──────────┤
                                                         ▼
                                       close after the last file
                                            │             │
                                full inventory         Cert.finish
                                complete trailers      empty + coverage
                                            └──────┬──────┘
                                                Verified
```

The [proof](Proofs/FamilyVerifier.bend) connects these stages.

1. `stream_state` proves that consuming frames one by one gives exactly
   the state obtained by checking the inventory and replaying projected
   game records independently. A file boundary resets statistics only.
2. `exact_acceptance` characterizes the Boolean result in both directions.
   The inventory must be in full mode with no outstanding count, at least
   one record and no open file. Independently, the projected records must
   pass `Cert.test` on the original array. The proof checks both clones
   of that array. It needs no claim that a count equals a population count.
3. `full_acceptance` supplies the game evidence. A rejected row cannot
   satisfy `check`. An invalid frame fails the inventory, even though
   its projection is harmless to the accumulated game evidence.
4. `certificate_sound` derives `Branches.InfinitePlay()` for the actual
   empty start. `certificate_zero` gives zero first-loss counts at every
   offset for one visible-turn policy. The definitions fix seven draws
   and ten columns. A proof-only snapshot connects the array to the
   existing record and coverage theorems.

The [protocol proofs](Proofs/FamilyNotices.bend) justify three decisions
at the boundary with the driver. `malformed_frame_rejected` rules out
full acceptance after a frame decodes as invalid. `stop_is_final` proves
that no suffix can restore acceptance after a stop notice.
`partial_cannot_certify` rules out a full verdict in single-file mode.

The [reader proof](Proofs/FamilyReader.bend) starts from family lines
and a list of files. Each file is a list of byte values represented by
`U32`. It defines two independent ways of deciding when to change files.

- `frames` examines the header and takes the requested number of bytes.
  A trailer is the only way to reach the next file. Exhausting the read
  budget inserts an invalid frame.
- `records` follows the notices from `push`. It continues on `More`,
  advances on `Receipt` and rejects on `Stop` or an exhausted budget.

`reader_equivalence` proves equality of their decisions for any inputs
and any per-file budget, even on rejection. The inner induction follows
one file to its trailer. The outer induction passes the resulting state
to the remaining files. `files_sound` and `files_zero` apply the two
survival conclusions directly to acceptance by this reader model.
The [illustrated proof](solution/figures/index.html) follows the game
argument from the first drop to the conclusion.

The initial table is a parameter so the proof applies even to an
untrusted table. The executable starts with a clear bitset and count
zero. No trust in the search, ordering, record cache hashes or receipts
is needed for the implication. The theorem describes survival under the
Bend rules. It does not specify a canonical file encoding or prove that
the printed statistics are correct.

The top-level laws use Bend templates. A `~` parameter takes a closed
input. The exported kernel proof treats those inputs as opaque, so it
cannot rely on their contents. The remaining premise is an equation
stating that the checker returns true for those same inputs. This is
why checking the algorithm does not require exporting the witness.

A concrete native verdict relies on the compiler, runtime, file reads
and the small driver faithfully executing the pure functions. The model
starts with the lines returned by the text reader and assumes a binary
read fills its request or reaches EOF. The executable also rejects I/O
errors and excessive line counts. It can stop before reading a suffix.
Checksums bind a run to particular files. They do not discharge the acceptance
premise inside BendTT. The Rust replay checks the selected strategy in
the canonical engine. A general formal correspondence between engines
is still open.

#### How a fixed rule can use the same certificate

After revealing the piece, count the bits left in the bag mask. For each
candidate in the usual rotation and column order, check that the placement
succeeds and that its successor can finish exactly that many draws in the
boundary set. Take the first candidate that passes. At zero remaining draws
the test reduces to a valid boundary with an exhausted bag. The next reveal
refills the bag. [BagPhase](Proofs/BagPhase.bend) proves the count across
both draw and play and is shared with [FirstLossSeries](Proofs/FirstLossSeries.bend).

This is an existence construction for a fixed policy. It can perform
substantial search per turn. The stored witness can answer directly by
following a record from the last bag boundary. Two records can choose
different winning moves at a shared turn. The fixed selector resolves
that choice consistently and can pick a move absent from both records.

[The failure proof](Proofs/FamilyPolicy.bend) goes in the other direction.
If a first-loss count is positive, [FirstLossSafety](Proofs/FirstLossSafety.bend)
produces a finite losing piece word. Trace it from the certified opening.
Each successful placement preserves the ability to finish the current bag.
At the last draw the landing must pass the predicate. Either this board
fails to win the next bag or the trace continues on a shorter word.
Running out of pieces without a failed return contradicts the loss.
Reflection moves the resulting obstruction to a representative. This
proves `representatives_zero` without enumerating future words or
assuming any particular recurrence for the loss series.

### From a found family to a root proof

```sh
scripts/gen-family-proof.py NAME family.txt table.txt [--mirror] [--roots FILE] [--group]
scripts/table-from-literal.py   # committed table literals back to table.txt rows
```

Writes `Tetris/<Name>Family.bend`, `Proofs/<Name>Table*.bend`,
`Proofs/<Name>TableCheck*.bend` and `Proofs/<Name>Family.bend`, and prints
the Makefile lines and the frontier replacement. When the roots are the
whole family and it contains the empty board, the last file ends in
`<name>_plays_forever : Branches.InfinitePlay()`; with `--roots` it proves
only that the listed roots hand off into the family. `--mirror` accepts
landings on mirror images. The final file re-checks every chunk, about
6.5 ms of CPU per edge. `Proofs/Wiring*.bend` and `Tetris/WiringFamily.bend`
are the generator's regression on links 0 and 1; regenerate them, do not
edit them.

### Width certificates

`scripts/gen-width-cert.py` turns `table.txt` rows into a `W.Cert`
literal. In the proof file state two computed facts,
`W.check(~into, cert) == True` and `W.roots(cert, Boards.boards(layer)) == True`,
each by `{==}`, and apply `width_handoff(~into, layer, cert, checked, rooted)`
from `Proofs/WidthCert.bend` to get `L.handoff(~F.every_move, ~into, layer)`.
`width_closed` gives `F.closed(~F.every_move, ~mem, boards)` and
`width_wins` the single-state form. `Proofs/ChainLink1Width.bend` is the
worked example. Cost: about 3.5 to 4 ms of CPU and 17 KB of memory per
edge, against 8 to 11 ms and 64 KB for a strategy table.

### Layered families

`Tetris/LayeredFamily.bend` (alias `L`): `L.any_has(layers, board)`,
`L.all_boards(layers)`, `L.handoff(~cands, ~into, from)` and
`L.handoffs(~cands, ~all, layers)`. `Proofs/LayeredFamily.bend`:
`wins_mono`, `closed_mono`, `closed_append`, `layer_has`, `layers_cover`,
`handoffs_closed`, `handoffs_cons`, `layered_family_plays_forever` and
`two_layer_family_plays_forever`. To use a link proven into one layer
inside the general law, widen its landing test with `closed_mono` and
`layer_has`. A `~` argument must be closed at compile time, so a link's
landing test cannot come out of a run-time list.

### Lifting to the frontier's candidates

`Proofs/EveryMove.bend`: `wins_every_move(~cands, ~mem, depth, state, won)`
and `closed_every_move(~cands, ~mem, boards, closed)` turn a result for
any candidate function, such as `T.moves(table)`, into the same result
for `F.every_move`. `wins_wider` is the general form for a candidate
function with `Lists(~wide)`.

### Strategy tables

`Tetris/StrategyTable.bend` (alias `T`): `Table` is a hashed trie from a
normalised `G.State` to an `Entry` of per-piece replies. `T.moves(table)`
is the candidate function (a singleton list, or `Nil` when the state is
absent), `T.has(table, state)` the key test, `T.check(~mem, table)` the
flat check, `T.check_entries(~mem, table, entries)` the same over part of
the entries, and `T.roots(table, boards)` tests that every listed board's
boundary state is a key. Laws in `Proofs/StrategyTable.bend`:
`table_wins`, `table_entry`, `table_closed`, `check_append`,
`table_family_plays_forever`, `check_split`. `T.check` plays through
`Fast.play` (`Tetris/FastPlay.bend`), proven equal to `G.play` by
`fast_play_same` in `Proofs/FastPlay.bend`; about 6 ms per edge, whether
or not it clears rows (`Fast.clear`, `fast_clear_same`). `Proofs/TableFamily.bend` has
`table_closed_family_plays_forever(~table, ~rest, checked, rooted)`, the
form the frontier would use. A file re-checks all its imports, so a split
check is paid again in the file that joins it. Write a table as a literal trie; the
checker's memory, not its time, limits a table: about 200,000 to 250,000
edges fit in 8 GiB, and `BUN_JSC_forceRAMSize` (bytes) bounds the
collector at some cost in CPU. The
generator used for `Examples/StrategyTable.bend` is the ignored
`artifacts/w1/gen/gen.py` in the worker-1 worktree.

### Analysing a grow checkpoint

`scripts/analysis/hub_predicate.py`, `hub_anatomy.py` and `hub_roots.py`
(run in that order, each with optional `GROW_TXT OUT_DIR`) read a grow
checkpoint and report which end boards are used most, their features,
the best simple predicate for them and the coverage per root.
`hubs_common.py` holds the shared reading and features.

### Complete plan search (C)

```sh
cc -O3 -march=native -std=c11 -pthread proofs-bend/search-c/complete.c -o artifacts/director/bin/complete
complete search -k MASK -d D -H H [-K HOLES] [-c CAP] [-t THREADS] [-s SECONDS] [-p] [-m bfs|dfs] -o OUTDIR
complete count  -k MASK -d D -H H [-p]
complete place N SEED          # outcomes of N random placements
```

`MASK` is the piece set (O=1, I=2, S=4, Z=8, T=16, L=32, J=64), `D` the
boards allowed per subset of the bag, `H` a height limit of the search,
`-p` allows one partner dependency per kind, and `-m dfs` is the exact
depth-first closure. It writes `family.txt` (a seed for the Bend
`prune`), `table.txt` and `plans.txt`. To compare engines, build
`Examples/RunPlaceCheck.bend` with `./scripts/bend ... -o` and `cmp` its
output for `N SEED` with `complete place N SEED`. A family the C search
reports is a claim until the Bend exact prune returns it as a fixed
point; `scripts/gen-strategy-table.py` accepts seven-kind tables only.

### Width-D strategy search (C)

```sh
cc -O3 -march=native -std=c11 -pthread proofs-bend/search-c/lattice.c -o artifacts/director/bin/lattice
lattice root   -k MASK -d D -H H [-K HOLES] [-b c0,..,c9] [-t THREADS] [-s SECONDS] [-x] [-n] [-M]
lattice search -k MASK -d D -H H [-K HOLES] [-c CAP] [-t THREADS] [-s SECONDS] [-w SECONDS] [-e SECONDS] [-O 0|1|2] [-r SEED] [-M] -o OUTDIR
lattice place N SEED           # same lines as complete place
```

A width-D strategy gives every subset S of the bag a set boards(S) of at
most D boards, boards({}) = {root}, such that every board of boards(S)
has a placement of every kind p outside S into boards(S + p). It contains
every D-robust plan of `complete`. `root` decides for one root whether a
width-D' strategy exists for D' = 1..D (`-n`: only D) and, unless `-x`,
counts the distinct and the minimal end sets; with `LATTICE_STRATEGY=FILE`
in the environment it writes the strategy found as table rows, which
`scripts/gen-family-proof.py` accepts. `search` is the exact depth-first
closure over minimal end sets. Outcomes: FOUND, EXHAUSTED (complete for
the class and limits), TIME_CUT or CAPPED (prove nothing). Confirm a
family with the exact Bend prune seeded with `family.txt` and
`FAMILY_KINDS` set, or with the generator and the checker. `-M` merges
mirror images; the existing prune cannot confirm such a family.

```sh
lattice close  -k MASK -d D -H H [-K HOLES] [-X DMAX] [-W h:k,..] [-B NODES] [-P NODES] [-L DEPTH] [-V 0|1|2] [-b c0,..,c9] [-t THREADS] [-s SECONDS] [-M] -o OUTDIR
lattice target -k MASK -d D -H H -T FILE [-m MAXNEW] [-b c0,..,c9] [-t THREADS] [-s SECONDS]
```

`target` decides exactly whether a width-D strategy from the root ends
inside the boards of FILE (ten columns per line), or with `-m M` has at
most M end boards outside them. `close` is the targeted closure: depth
first from the empty board, each board trying strategies that end in the
stack and accepted boards first, then with new end boards over the
height:holes tiers `-W`; `-X` allows a wider fallback. A board is dead
only when its last step is exhausted uncut; `-B`, `-P` and `-L` cuts make
it unknown and the outcome at best TIME_CUT. `OUTDIR/state.txt` makes a
run resumable, and a line `A W N root end1 .. endN` seeds a known
strategy. The source header lists the remaining flags.

`root` also takes exact options that never remove a strategy (`-E 1`
minimal conflict sets, `-F`/`-Z` suffix checks, `-k2 K` sub-bag checks)
and one restriction, `-N NEW` (placements adding at most NEW holes): what
it finds is real and its "none" proves nothing. `target` and `close`
accept it too: a board that fails under it is unknown, never dead, and
the run ends FOUND or TIME_CUT. `-C R` requires each new end board to lie
at least R cleared rows below its root (also a restriction), `-p LMAX`
tries the cleared-row tiers from LMAX down, `close` prints `DEPTH` lines
per bag, and `LATTICE_STRATEGIES=FILE` dumps every accepted strategy. `lattice sat` (build with `-DLATTICE_Z3 -lz3`) is a lazy
z3 formulation; it decides small height limits and runs out of memory at
height 8.

### Exact safe set of the row-capped game (C, symbolic)

`search-c/symbolic.c` computes the exact safe set of the bag game played
on a board of H rows, over every board, with no hole or shape limit. It
holds board sets as binary decision diagrams (its own package, no
library; the diagram modes run on one thread, `prune` on several).

```sh
cc -O3 -march=native -std=c11 -pthread proofs-bend/search-c/symbolic.c -o artifacts/director/bin/symbolic
artifacts/director/bin/symbolic check                      # must print CHECK_OK
artifacts/director/bin/symbolic run -H 6 -T 1 -j 3 -v -M 7.5 -s 14000 -o artifacts/director/symbolic/H6p
```

- **Game.** The engine is `play` from `lattice.c`, copied; the capped game
  replaces the loss row 20 by H. A capped move is a move of the real game,
  so a set closed under the cap is closed in the real game.
- **State.** A board and the nonempty set S of kinds left in the bag. The
  safe set is the largest set in which every kind in S has a move to a
  member with that kind removed (an emptied bag refills).
- **Iteration.** `B_0` is every board without a full row. `B_{i+1}` is the
  boards that win one whole bag into `B_i`, built over the 127 subsets by
  increasing size. It stops when `B_{i+1} = B_i`.
- **Output.** One `ITER` line per iteration (nodes, exact board count,
  peak nodes, seconds, whether the empty board is in), then
  `SAFE_RESULT H=<H> EMPTY|NONEMPTY root=<in|out> iterations=<n>`, or
  `SAFE_RESULT ... CUT reason=<memory|time|iterations>`. A cut proves
  nothing.
- **Reading a result.** `EMPTY` at H is exact: no strategy keeps every
  board within H rows forever, from any board; it then holds for every
  smaller cap. `NONEMPTY root=in` would mean a closed family containing
  the empty board exists; it would still have to be exported, shrunk and
  replayed in Bend before it proves anything here.
- **Resume.** `B_i` and every finished subset are written under `-o`; a
  rerun with the same options continues from them.
- **Processes.** `-j N` runs each subset size on N forked processes.
  Each builds its own diagrams under a cap of `-M / N`, so `-M` caps the
  whole run. Files are identical to a single-process run. `-U 0|1|2`
  chooses the work unit (a subset, a one-piece step, or one-piece steps
  only where a subset size has fewer than 2N subsets left; default 2).
  `OUTDIR/subsets.log` has one line per unit with seconds, nodes and
  peak memory. A process stopped by time or memory ends the run with a
  `CUT` line and loses no finished file.
- **Boundary rows.** `-b ROWS` keeps bag-boundary boards below row
  `ROWS` while boards inside a bag may use all H rows. The result is the
  largest closed set of that shape, a subset of the safe set at cap H.
  `NONEMPTY` is still a closed family of the real game; `EMPTY` then
  says nothing about cap H. `check -W w -H h -b ROWS` compares it with
  explicit enumeration. Use a separate output directory per `-b` value.
- **Partitioned mode.** `-T 1` keeps every set as up to 1,023 diagrams,
  one per pattern of the top row, in append-only parts files (about 4.5
  bytes per node, flushed after every part; a cut subset resumes at its
  next part). A one-piece step for one top-row pattern reads only the few
  target parts that pattern can lead to, so peak memory follows the
  largest part, not the whole set. It needs the default `top` order and
  costs about 2.3 to 2.5 times the time of the whole-set path. Whole
  `.bdd` files in the output directory are converted on first use.
  `check -T 1` compares this path with explicit enumeration (the
  configurations with another order are skipped).
- **Memory.** `-M` is the resident-memory cap of the whole run; N
  processes get `-M / N` each, drop caches near it and stop with a
  memory `CUT` above it.
- **Other modes.** `split` prints how a saved set divides under a key
  and order; `cmp` compares two saved sets part by part; `upgrade`
  rewrites an older parts file.
- **Export.** `symbolic export -o FILE [-n LIMIT] PARTS` writes every
  board of a saved `-T 1` set as one line of ten column words (bit r of a
  word is the cell at row r from the floor, the format of `family.txt`).
  It prints `EXPORT_OK` only when the boards written equal the exact
  count, and `EXPORT_REFUSED` above LIMIT (default 5,000,000).
- **Extract.** `symbolic extract -H H -k MASK -o DIR [-b "c0 .. c9"]
  [-m count|worst] [-x 0|1|2] PARTS` builds a closed family from a start
  board (default: the empty board) using the saved set only as a
  membership test on single boards. Each family board is solved by an
  exact search over (board, kinds left) inside one bag, with every end
  board required to lie in the set; end boards join the family until
  none is unprocessed. `-m` selects the strategy: fewest orders ending
  outside the family so far (`count`) or the best worst case (`worst`),
  ties broken by one fixed preference among boards. `-x` shrinks the
  result by re-solving every board against the final family (1: in
  discovery order, 2: most used boards first; 2 is usually smallest).
  Output: `DIR/family.txt` and `DIR/table.txt` in the `lattice` table
  format. `EXTRACT_FAIL` names a board with no strategy into the set,
  which is expected when the set is not a fixed point. A separate pass
  that uses none of the search code replays the table from every family
  board against every bag order and prints `EXTRACT_OK boards=N edges=E`.
  Confirm a family with the exact Bend prune: copy `family.txt` to
  `walk.txt` in a fresh `FAMILY_DIR`, set `FAMILY_KINDS`, and run
  `./scripts/run-family-search.sh prune NAME H 0 H 0 2000000 1 SECONDS all`;
  `PRUNE_FIXED_POINT live=N entry=WON` with N the family size confirms
  it. A family of a sub-bag game is calibration, not a result about the
  standard game. `scripts/gen-strategy-table.py` reads seven-kind tables
  only, so a sub-bag family has no generated Bend proof.
- **Prune.** `symbolic prune -H H -k MASK [-t THREADS] [-s SECONDS]
  [-M GiB] [-y 0|1] [-v] -o DIR (UNIVERSE.txt | -u rows:B)` computes the
  largest subset F of an explicit list of boards from which every bag
  order is won back into F with every board inside the bag within H rows
  (H up to 20). The universe is a file of lines of ten column words (the
  `export` and `family.txt` format) or, with `-u rows:B`, every board
  within B rows without a full row (B at most 2). Each round decides
  every live board against the previous live set by an exact search; a
  board whose saved end boards are all still live is not searched again.
  With `-y 1` (default) and a universe and kinds closed under mirror
  image, only one board of each mirror pair is searched, after a startup
  check that the engine commutes with the reflection. It prints
  `ROUND i live=N removed=M decided=D kept=K` per round, then
  `PRUNE_FIXED_POINT live=N root=in|out`, and writes `DIR/family.txt`.
  `-s` ends a slice with `PRUNE_CUT`; the same command resumes from
  `DIR/prune.state`. `-n N -r SEED` instead decides N random boards for
  one round and prints `PRUNE_SAMPLE`. A cut or a sample proves nothing.
  `root=out` is exact for the listed universe only: it says nothing
  about families that use other boards. Universes whose boards are all
  hole-free, or have holes in one column only, are much faster (extra
  sound cuts apply; a `-DHCCHECK` build re-decides with the plain rule
  every position the one-column cut rejects and exits with `HCCHECK:`
  if one wins). A build with `-DPBCHECK` compares every
  incrementally generated placement with the engine and the cut with
  its plain row-by-row form, and exits with `PBCHECK mismatch` on a
  difference; use it on a sample after any change to the search. With
  `-v`, a sample or a round also prints states per number of kinds
  left. `-l K` writes `DIR/round_<i>.txt`, the live set after
  every finished round, and with K above 0 stops after round K with
  `PRUNE_STOP`; a rerun with a larger K (or `-l 0`) continues. A sample
  with `-o DIR` writes `DIR/sample.txt`: each drawn board, 1 or 0 for
  wins or loses, and with `-v -v` the mask of first kinds that refute
  a losing board (`PRUNE_REFUTE` prints the counts). A bag never
  changes the parity of the cell count, so list boards of one parity
  only (even, to follow the empty board). With the environment
  variable `PRUNE_ROOTS=FILE` a sample decides exactly the boards
  listed in FILE (each must be in the universe) instead of a random
  draw; `-n` must still be positive. `PRUNE_ROOTS_OUT=1` removes the
  listed boards from the landing boards. A sample with `-o DIR` also
  writes `DIR/ends.txt`: an `R` line per winning board, then `E` lines
  with the end boards of the one strategy the search found (which
  strategy is found depends on the thread count and the layout; the
  decisions do not).
  `-u sky:B[,even]` (B up to 8) is the universe of every hole-free
  board with heights up to B and no full row, with `,even` only the
  even cell counts; it is never listed. It uses the compact layout:
  a board is its ten heights, its index a base-(B+1) number, and the
  universe, the live set and the status take 4 bits per index, with
  no hash table. A file whose boards are all hole-free with heights
  up to 8 switches to the same layout (`PRUNE_SKY=0` keeps the old
  table). Boards, round files, samples and the universe hash are the
  same in both layouts. `-e 0` keeps no end lists, so every live
  board is decided again each round (the same live sets, far less
  memory); `-e 1` always keeps them; the default keeps them while
  they fit in a fifth of `-M` and drops them at the end of the round
  that passes it (`PRUNE_ENDS off`). State files: `PRUNE_STATE1`
  (table, no lists), `PRUNE_STATE2` (table, lists), `PRUNE_STATE3`
  (compact; refused by the table layout and by binaries before
  2026-12-13); the compact layout also reads 1 and 2. In the compact
  layout the per-thread memo is capped (`PRUNE_MEMO_MB` overrides):
  since 2026-12-13 at 8 MiB in every layout. The search orders
  placements by a score and remembers a move per kind and position
  ("hints") so that different orders meet in the memo; these change
  which strategy is found first, never a decision. Two more sound
  cuts apply: the columns that hold empty cells of rows that must
  clear have to be covered by one interval per piece left, and a
  placement that adds too few cells to those rows is rejected before
  its board is built. A `-DCCCHECK` build re-decides every position
  the column cut rejects without it and exits with `CCCHECK:` if one
  wins. `PRUNE_CHAOTIC=1` (compact layout, off by default) removes a
  losing board from the live set at once: the fixed point is the
  same, the per-round sets and round files are not, and a run needs
  fewer rounds. Since 2026-12-14 a `-s` cut in this mode keeps the
  decisions of the running round and saves the round's starting live
  count (`PRUNE_STATE4`, refused by older binaries), so a resumed
  round goes on where it stopped and slices may be shorter than a
  round; a round ends the run only when nothing left the live set
  during the whole round, across cuts. `PRUNE_SKY=2` forces the
  compact layout for any hole-free list with heights up to 8, such as
  a sub-list of a height-6 family, which otherwise loads as a table
  and refuses this mode.
  **Verify.** `search-c/verify_family.c` is an independent checker
  of a closed family (own pieces, drop, clear and loss code):
  `cc -O3 -std=c11 -o BIN/verify_family proofs-bend/search-c/verify_family.c`.
  `scripts/verify-family-chunks.sh FAMILY FIRST COUNT [CHUNK] [MAXSECS]`
  (`BIN`, `OUT`, `THREADS` in the environment; `BIN` holds `symbolic`
  and `verify_family`) pipes the strategies of a `PRUNE_ROOTS` sample
  written with `PRUNE_STREAM=FILE` into `verify_family run` and
  appends `CHUNK_OK` or `CHUNK_FAIL` to `OUT/chunk_<i>.log`; a rerun
  skips finished chunks. `verify_family summary FAMILY OUT/chunk_*.log`
  prints `VERIFY_OK` when the chunks cover every line once; it trusts
  the `CHUNK_OK` lines. Engine check against `crates/tetris-game`:
  `verify_family xgen SEED N > Q`, then
  `cargo run --release -p tetris-game --example drop_sets < Q | verify_family xcmp Q`
  must print `XCHECK_OK`. `verify_family mutate MODE FAMILY` makes
  the negative controls (illegal, endout, dropmove, droproot,
  duproot, truncate).
  `PRUNE_INHOLES=K` (prune, samples and share) restricts the game:
  a placement is legal only if the board after the drop and its
  clears has at most K holes; K=0 is play on hole-free boards only.
  The listed roots are taken as given. A state file written under
  another restriction is refused. `PRUNE_INHOLES_CHECK=1` with `-n`
  decides every sampled root again by plain recursion (no cut, no
  memo) and prints `CHECK_OK` or the first disagreement.
  `PRUNE_ZONES=MASK` (prune, samples and share) restricts the game:
  bit i (0 to 8) is a wall between columns i and i + 1, and no
  placement may straddle a wall (16 is 5|5, 68 is 3|4|3, 40 is
  4|2|4, 130 is 2|6|2). It combines with `PRUNE_INHOLES`. A mask
  that is not its own mirror image turns the mirror reduction off.
  A state file written under another mask is refused.
  `PRUNE_INHOLES_CHECK=1` checks the walls too.
  The cheap board model: `Tetris/Model.bend` (`M.play`, `M.normal`,
  `M.decode`), `Tetris/ModelReplay.bend` (`MR.wins(root, steps,
  fam)`), bridge statement `ModelPlaySame` in `Proofs/Model.bend`
  (proven: `model_play_same` and `model_play_same_holds` in
  `Proofs/ModelPlaySame.bend`; the facts behind it are in the other
  `Proofs/Model*.bend` files, against `Fast.play` of
  `Proofs/FastPlay.bend`). `M.normal` alone is not kept by play
  (`Examples/ModelNormalGap.bend`); the kept invariant is
  `MG.good` (`model_play_good`, `Proofs/ModelGood.bend`).
  `model_replay_wins` (`Proofs/ModelReplay.bend`) turns
  `MR.wins(root, steps, fam) == True{}` on a good root into
  `F.wins(~F.every_move, ~inv, 7n, G.State{M.decode(root), 0})`,
  given that boards accepted by `fam` decode into `inv`; see
  `Examples/ModelReplayWins.bend` for a complete use.
  To measure a replay in the checker: build
  `search-c/model_trace.c`, run `model_trace MAXRECORDS < STREAM >
  TRACE` on a strategy stream, then `python3 -I
  scripts/model-bench/gen_replay.py TRACE OUT.bend FIRST COUNT` and
  `scripts/model-bench/measure.sh OUT.bend`. Native cross-check
  against `G.play`: `python3 -I scripts/model-bench/gen_xcheck.py
  OUT SEED TRACE...`, `./scripts/bend Examples/RunModelCheck.bend -o
  BIN`, `BIN OUT +RTS --threads 1 --gpu off`, which must print
  `MODEL_XCHECK_OK`.
  `scripts/eval-bench/run.sh [1 2 3 4]` reruns the checker-throughput
  measurements (step cost, hole-free placement, one-bag search, board
  sets) and prints CPU seconds and peak memory per file; it writes
  under `artifacts/director/eval-bench/` and needs the witness family
  file for item 4 (`FAMILY=PATH` overrides).
  `scripts/family-diagram.py FAMILY.txt [ORDER [random]]` prints the
  size of the merged decision diagram of a hole-free list (ten
  heights per board, column order ORDER), or of a random set of the
  same size in the same universe.
  Experimental, for shrinking a closed family: `PRUNE_SHRINK=F`
  (compact layout, `-y 0 -e 1`) goes on after a fixed point with the
  empty board in: it keeps the boards reachable from the empty board
  under the stored strategies, takes out the fraction F used least
  often as end boards, and runs to the next fixed point, writing
  `DIR/shrink_best.txt` at each one that keeps the empty board
  (`SHRINK_OK`) and undoing a step that loses it (`SHRINK_UNDO`).
  `symbolic funnel -H H -k MASK -o DIR UNIVERSE.txt` grows a family
  from the empty board inside a closed list, preferring end boards
  already chosen. Both leave every decision exact and only choose
  among winning strategies; confirm any family they write with a
  plain `prune` (one round, nothing removed). `scripts/gensky.c`
  (`gensky B D BUMPMAX [OUT]`) lists the even hole-free boards with
  heights up to B, adjacent height steps up to D and bumpiness up to
  BUMPMAX.
- **Share.** `symbolic share -H H -k MASK -o DIR [-s SECONDS] [-M GiB]
  FAMILY.txt` measures the size of one certificate for a whole closed
  family: a table from each state (board, kinds left) to one move per
  remaining kind, fixed once chosen, so a state reached from several
  boards or orders is stored once. It prints states and edges (one
  edge is one state and one remaining kind) in total and per number
  of kinds left, then replays every order from every family board
  through the stored moves and prints `REPLAY_OK` when every end
  board is in the family. `SHARE_STRAT=first|reuse|same` chooses how
  moves are picked, `SHARE_ORDER=bfs|file` the order of roots,
  `SHARE_ROOTS=N` stops after N roots (not a closed certificate),
  `SHARE_DUMP=1` writes `DIR/cert.txt` for
  `search-c/verify_share_cert.py FAMILY CERT MASK`, an independent
  replay in Python. A `-s` cut resumes with the same command.
  Measurements on top, all opt-in: `SHARE_RULE=a|an|b|c|k` (with
  `RULE_WIN=N`) builds a rule table beside the certificate, keyed by
  a signature of the decision (a: kinds left and the ten relative
  heights; an: their number instead of the set; b: a window of N
  columns at the lowest column, the maximum height and a hole bit;
  c: the sorted height steps; k: the ten heights cut at N), and
  prints `RULE_PROGRESS` with the distinct signatures and the
  conflicts (a stored move that loses at another state);
  `SHARE_POSFREE=1` prints how often a piece's move at a board is the
  same for every set of kinds left; `SHARE_SAVE=1` checkpoints at
  `SHARE_ROOTS`.
  `SHARE_DIAG=1` (share) builds, for the finished strategy, the
  decision diagram of every set of boards per used-kinds set and of
  every part per (kind, move), one level per column, and prints
  `DIAG_DEPTH` and `DIAG_TOTAL` (states, edges, nodes, ratios).
  `SHARE_DIAG_ORDER=lr|rl|co` picks the column order (unset: all
  three), `SHARE_DIAG_ROWS=1` adds one level per row for the sets,
  `SHARE_DIAG_CHECK=1` expands every part, replays its move and
  prints `DIAG_CHECK`. `SHARE_STRAT=low` plays the lowest winning
  move id.
- **Close.** `symbolic close -H H -k MASK -u PRED [-b "c0 .. c9"]
  [-m first|count|worst] [-x 0|1|2] [-y 0|1] [-s SECONDS] [-M GiB] [-v]
  -o DIR` grows a closed family from one start board (default: the
  empty board) inside a universe given by a predicate, never listed.
  `PRED` is a comma-separated conjunction of `rows:B` (height at most
  B), `sky:B` (no holes, column heights at most B), `holes:K`,
  `cells:C` and `file:PATH`. Boards are open, won, dead or good. Dead
  means an exact one-bag search found no strategy into the universe
  minus the dead boards; good means inside a closed subset already
  found. It prints `CLOSE_OK boards=N edges=E` after the `extract`
  verifier has replayed `DIR/table.txt` from every board of
  `DIR/family.txt` against every bag order within H rows;
  `CLOSE_ROOT_OUT` when the start board is dead (exact: it is in no
  closed family inside the universe); or `CLOSE_CUT`, which proves
  nothing and resumes from `DIR/close.state` with the same command. One
  thread. The family found depends on timing. Confirm a `CLOSE_OK`
  family with `symbolic prune` and the Bend prune as for `extract`.
- **Options.** `-H` rows, `-W` columns (narrower only for checks), `-k`
  kinds, `-O` variable order (`top`, `bottom`, `ctop`, `cbottom`), `-P`
  column order, `-X 0|1|2` construction, `-M` memory cap in GiB (default
  8, hard stop), `-s` wall limit, `-i` iteration limit, `-v` statistics.
  Experimental and off by default: `-S` (start each subset from the
  previous iteration's set), `-R` (restrict each move's union by the
  running intersection), `-K` (keep work files). `-S` and `-R` gave
  identical files and no speed-up at cap 4.
- **`check`.** Compares the symbolic iteration with explicit enumeration
  on 21 small configurations (10x2, 4x4, 5x4, 6x3, 4x5 boards; the 7-bag
  and six sub-bags; four variable orders; permuted columns): exact
  counts and the membership of every board at every iteration, and the
  one-piece step on random targets for all three constructions. It first
  compares the parameterised engine with `play` on a million random
  placements.

### Invariants

`Proofs/Invariant.bend`: `invariant_plays_forever(~cands, ~inv, ~step, start)`
concludes `Branches.InfinitePlay()` from a Boolean test `inv` on boards,
`start: inv(G.empty()) == True` and `~step: Inv.Step(~cands, ~inv)`, a
proof that every board passing `inv` wins one bag into boards passing
`inv`. Use it when the family is a described class with a general
closure proof. Pass the universe as ordinary data with an equality to
`Inv.all_boards(Inv.wrap(Inv.words(32n)))`. The filter and completeness
arguments work on the abstract list. Expanding it during type conversion
would require enumerating all boards.

[FamilyReturn](Proofs/FamilyReturn.bend) gives an alternative when an
opening has already been proved. `infinite_play_or_failed_return` yields
infinite play or a passing board that fails the one-bag test under
`F.every_move`. A failed return rules out that target for that board
and horizon. It does not rule out other targets or longer strategies.
[The invariant example](Examples/Invariant.bend) uses the step hypothesis
once, precisely at a purported failed return.

### Boards that force a bag onto a small target set (C, funnelback)

`search-c/funnelback.c` computes `Pred(T)`: the boards from which the
player, seeing the current piece and the kinds left, forces a whole bag
to end on a board of the target file T. There is no height or hole cap.
Build with
`cc -O3 -march=native -std=c11 -pthread -o BIN/funnelback proofs-bend/search-c/funnelback.c`.
Boards are lines of ten column words, bit r for row r.

| Command | What it does |
|---|---|
| `funnelback pred -c 0 -o OUT TARGETS` | Writes `Pred(TARGETS)`; `-c 0` confirms every output board with the forward search. |
| `funnelback gen rows2\|low:H:K [-e] -o FILE` | Writes a universe: boards within two rows, or height up to H with at most K holes; one board of each mirror pair; `-e` keeps even cell counts. |
| `funnelback graph -t N -s SECONDS [-l LO -h HI] -o EDGES UNIVERSE` | `Pred` of every single board of the universe, appended to EDGES. The same command resumes. |
| `funnelback cycle [-c] UNIVERSE EDGES...` | Census, strongly connected parts and cycles; a board and its mirror image are one node. |
| `funnelback pairs -n N -o OUT UNIVERSE EDGES...` | `Pred` of pairs made of a target and a near variant. |
| `funnelback selftest -n N` | Every move from N random boards must be recovered by the inverse-move generator. |
| `funnelback fcmp TARGETS UNIVERSE` | Decides every universe board by forward search and compares with the backward answer. |

The tool first runs passes that skip large bag subsets and over-approximate
them; an empty answer from such a pass is exact, and every non-empty answer
comes from the final exact pass. `FUNNEL_NOSKIP=1` runs the exact pass only.
Mirror images of targets are not added for you: put them in the target file.
Results are in [STATUS](STATUS.md#forcing-a-bag-onto-one-board-only-tall-boards-can-and-no-cycle-worker-1).

### How few end boards a bag can be forced onto (C, width)

`search-c/width.c` measures the width of a board: the least number of
end boards (mirror images counted as one) onto which a one-bag strategy
forces every order. Build with
`cc -O3 -march=native -std=c11 -pthread -o BIN/width proofs-bend/search-c/width.c`.
A board is ten column words in quotes; several boards are separated by `;`.

| Command | What it does |
|---|---|
| `width solve -b BOARD [-m M] [-s SEC] [-w W]` | Looks for a strategy with at most M end boards and checks it. A witness is exact; no witness proves nothing. `-w` prefers low end boards (a search knob). |
| `width g1par -b BOARD -o DIR -t N -s SEC` | Exact: every single board the bag can be forced onto. Saves finished parts in DIR; the same command resumes. |
| `width check -b BOARD -e "ENDS"` | Separate forward check that every order can be forced onto ENDS or their mirror images. |
| `width batch -i LIST -o OUT -t N -s SEC` | `solve` for every board of LIST; resumable. |
| `width close -i LIST` | The largest subset of LIST in which every board can be forced back into the subset (at most 510 boards). |
| `width xtest`, `width xcmp` | Engine self-test, and comparison with the Rust engine through `verify_family xgen`. |

Results are in [STATUS](STATUS.md#most-boards-can-force-a-bag-onto-one-or-two-boards-the-strategies-found-pile-up-worker-2).

### Collect narrow level bags and take the closed part (C, bandclose)

`search-c/bandclose.c` collects boards with narrow one-bag strategies
that stay inside a band and takes the exact largest closed subset at
thousands of boards. Build with
`cc -O3 -march=native -std=c11 -pthread -o BIN/bandclose proofs-bend/search-c/bandclose.c`.
The band is `-L` least cells, `-C` most cells, `-H` height, `-K` holes.
It chooses what is collected and never enters an exact answer.

| Command | What it does |
|---|---|
| `bandclose collect -i SEEDS -o OUT -t N -s SEC -u SEC BAND` | Breadth first from SEEDS: a narrow strategy per board (annealing; end boards outside the band cost more), its end set shrunk and checked exactly. One line per board; the same command resumes. `-F 1` expands only boards whose end boards all stay in the band. |
| `bandclose close -i OUT[,OUT..] -d DIR -t N -s SEC BAND` | The largest subset of the in-band boards in which every board can force a bag back into the subset. Rounds are written to DIR and resume. A search cut by `-x` removes the board, so the result is still closed. `-L 0 -C 200 -H 20 -K 200` switches the band off. |
| `bandclose verify -i FAMILY` | Checks a family file line by line with the separate forward checker. |
| `scripts/demand-close.py BIN MEMBERS DIR WALL [-x CUT] [-p PART ..] [-r BOARD] [-R all] [-a 1]` | Is the root (default: the empty board) in a closed subset of the boards listed in MEMBERS, at any width? Searches only boards reachable from the root through valid strategies, in slices of `bandclose close` on four threads. Prints `CLOSED boards=N` and writes `DIR/family.txt` (check with `verify`), or `ROOT_OUT`, or `CUT`; resumes from `DIR/state.txt` with the same command. A cut search counts as dead, which makes `ROOT_OUT` inexact; with `-a 1` (fresh DIR) it counts as alive for good and `ROOT_OUT` is exact. `-R all` takes every board as a root in turn and ends `ALL_OUT` when the set has no closed subset. `-p` imports a `round_1.part` that `close` made on the same set. |
| `scripts/demand-close.py ... -R sweep` | No root: searches every live board without a valid strategy, in slices of at most 30 minutes, until none is left. Ends with `SWEEP_CLOSED boards=N assumed=K` (the largest closed subset, in `DIR/family.txt`; real only when K is 0), `ALL_OUT`, or `CUT` at the wall limit (rerun to resume). When a slice has time to finish the closure of the live boards by itself, cut ones included, the run ends there with `ALL_OUT exact` or with `SWEEP_CLOSED ... family=DIR/slice/closed.txt`. |
| `plancover run -f FAMILY -o OUT -a FIRST -n COUNT [-t N] [-W WMAX] [-s1 S] [-s2 S] [-s3 S] [-L LIST]` | `search-c/plancover.c` (build line in its header). For a seeded sample of FAMILY: is there a fixed plan (one placement a kind) whose every order ends inside FAMILY, a strategy with one board for each set of kinds used, or one with at most WMAX boards a set. One line a board: `fp`, `w1`, `w2` are `Y`, `N` (exact) or `C` (cut by the time limits `-s1` to `-s3`). `plancover summary N FILE..` prints the table; a later line for the same index replaces an earlier one. `python3 -I search-c/plancover_check.py check FAMILY LINES N` replays the fixed plans with its own drop code; `... widths FAMILY LINES WIDTH_BINARY N` checks the others with `width check`. |
| `bandclose bandforce -i LIST -o OUT BAND` | Exact: can the board force every order to end inside the band, at any width. |
| `bandclose pair -i PAIRS -o OUT BAND` | Two sibling boards searched apart and then jointly; reports how many end boards they need together. |
| `bandclose shrink -i CLOSED -o OUT [-r ROOTS]` | Removes boards one at a time while a closed subset holding ROOTS remains. |
| `bandclose xtest` | Engine self-test. |

The closed-subset step costs 5 to 10 ms a board. Results are in
[STATUS](STATUS.md#narrow-level-bags-do-not-form-a-closed-set-they-make-holes-and-never-meet-worker-2).

### Grow a family from layer 1 with narrow level bags (C, levelwalk)

`search-c/levelwalk.c` grows a family from the two layer-1 boards. Build with
`cc -O3 -march=native -std=c11 -pthread -o BIN/levelwalk proofs-bend/search-c/levelwalk.c`.
The limits `-C` cells, `-H` height and `-K` holes are search knobs.

| Command | What it does |
|---|---|
| `levelwalk run -d DIR -s SEC -t N [-C -H -K] [-u SEC] [-w W] [-q fifo\|low]` | The walk. State is in `DIR/state.txt` and the same command resumes; progress in `DIR/walk.log`, stuck boards in `DIR/stuck.txt`. `-u` is the time per board, `-w` the weight on rough end boards. |
| `levelwalk stats -d DIR` | Counters and the shape of the family. |
| `levelwalk close -d DIR [-o FILE] [-a 1]` | Exact: the largest closed subset of the family (with `-a 1`, of every board seen), re-checked by the separate checker; says whether the layer-1 boards are in it. |
| `levelwalk one -b BOARD [-f FAMILY]` | Resolves one board against a family file, for tuning. |

Results are in
[STATUS](STATUS.md#a-level-narrow-walk-from-layer-1-does-not-close-either-worker-1).

### Every board that forces a bag onto one given board (C, oneback)

`search-c/oneback.c` is a copy of `funnelback.c` with the mode `back`.
Build with
`cc -O3 -march=native -std=c11 -pthread -o BIN/oneback proofs-bend/search-c/oneback.c`.

| Command | What it does |
|---|---|
| `oneback back -t N -s SEC [-T SEC] [-M CELLS] -o EDGES TARGETS` | For every board of TARGETS (one per line), the exact set of boards that force a bag onto it or its mirror image. Writes `e IDX board` lines and one `t IDX STATUS NPRED ..` line per target (`E` empty, `N` non-empty, `X` cut); the same command resumes. `-M` keeps only predecessors of at most that many cells, exact for that slice. |

The other modes are those of `funnelback`. Results are in
[STATUS](STATUS.md#backward-from-boards-with-holes-single-board-handoffs-almost-always-drain-and-no-cycle-worker-1).

### Single-board handoffs, forward and backward (C, onecycle)

`search-c/onecycle.c`. Build with
`cc -O3 -march=native -std=c11 -pthread -o BIN/onecycle proofs-bend/search-c/onecycle.c`.

| Command | What it does |
|---|---|
| `onecycle g1 -b BOARD [-t N] [-x SEC] [-m MASK]` | Exact: every single end board of BOARD. About 20 minutes on four threads for the full bag; `-m` runs a sub-bag. A time limit is reported as CUT. |
| `onecycle batch -i LIST -o OUT -t N -s SEC -x SEC1` | The same for a list; resumable. |
| `onecycle back -i LIST -o OUT -t N -s SEC [-q 1 -c CMAX -W WMAX]` | Exact: every board that forces a bag onto each target or its mirror image; about 3 s a target. `-q 1` also queues the predecessors found, limited by rows cleared and cells (search knobs). |
| `onecycle graph -i OUT[,OUT..] [-o FAMILY]` | Rates, cell changes and cycles of the edges in the files. |
| `onecycle pairs -i PAIRS -g G1FILE` | Whether two sibling end boards share a single end board, from computed lines. |

Its backward mode and `oneback back` are separate implementations and
agree on 80 sampled targets. Results are in
[STATUS](STATUS.md#the-forward-list-of-single-end-boards-is-too-slow-a-second-backward-search-agrees-no-cycle-worker-2).

### Research plan for symbolic viability

**Research question.** Can a short rule for admitting boards at bag refills
support one online strategy from empty against every legal draw? Look for
a sufficient region. The largest winning region is a useful reference on
small games, but computing it is unnecessary for a positive certificate.
The [first review](STATUS.md#first-symbolic-viability-review) covers steps
0–2. The [open leaves](OBLIGATIONS.md#open-obligations) and
[current frontier](Proofs/InfinitePlay.bend) are unchanged.

**Start with one comparison.** Take identical geometric features. Require
them first at every draw and then only at refills. In both cases let the
controller see the complete legal state. If only the second method works,
we have isolated a cost of describing the middle of a bag. If both fail
on a known win, we need a better way to distinguish boards.

The [two-board control](#when-a-refill-rule-needs-fewer-features) below
separates these methods in a reduced game. The next [objective](#objectives-in-execution-order)
is to learn a short predicate with a certified selector. Review progress
at the [stopping points](#execution-and-stopping-rules).

#### Hypotheses and decision criteria

| ID | Testable claim | Evidence that would change the plan |
|---|---|---|
| H1 | The truncated skyline and two flags decide immediate height-seven feasibility. | A same-code pair with opposite answers for one action refutes this signature. |
| H2 | A fixed coarse partition admits a closed union containing empty. | Exact lower elimination of the initial class rules out **every** union of that partition containing empty. Split before trying a more complex learner on the same inputs. |
| H3 | Restricting membership only at refills can save features on the standard board. | Compare the two fixed points with full-board actions. The gap already occurs in a reduced game below. Keep per-draw checks if they certify the same target more cheaply. |
| H4 | A compact certificate can be learned without enumerating the whole winning set. | Require a verified win with smaller serialized predicates and action rules than the explicit reference on the same objective. Report verifier work separately. |
| H5 | The full game has a recurrent family reachable from empty. | A concrete closed family plus entry settles the goal. A refutation must establish forced loss from empty under all the standard rules. |

H1 and H4 concern compression. A failure of either leaves the safety proof
route open. For H2 and H3 freeze the partition, game and action set before
comparison. For H4 use the same board encoding and count any helper tables.
A verified but larger witness still counts toward the survival objective.

#### The certificate to construct

Use [Game](Tetris/Game.bend) and the [one-bag evaluator](Tetris/BoundaryFamily.bend).
A valid board has no full row and no occupied cell above row 20. For a
nonempty set of available pieces `R`, reveal any `p` in `R`, then choose a
rotation and column using the full board, the current piece and the remaining
bag. No hold or preview. A reply succeeds only on `Played` after clearing,
with the exact successor board and bag. The predicates below include validity.

```text
A(B)       = board B is valid
K(B)       = refill predicate to discover
J[R](B)    = sufficient condition for finishing the rest of this bag in K

J[empty] = K                    terminal obligation after the seventh piece
J[full]  = K                    start of a fresh bag

For every nonempty R and every B in J[R]
    A(B) holds
    for every p in R
        some legal action a gives Played(B', R without p, lines)
        with B' in J[R without p]
```

Use the raw zero mask as the **endpoint** before refilling. At a fresh
start the engine draws identically from zero and 127. The actual new game
stores 127. At a visible turn, the current piece and post-draw mask recover
the pre-draw mask. A policy may choose different moves in different bags.
A single move per feature class would impose an additional restriction.

The proof proceeds in this order.

1. Prove each local implication, including validity, for every board it
   admits. Choose the first passing move in a fixed order and prove the
   selector satisfies that implication. No choice depends on a future draw.
2. Induct on the number of remaining pieces. At zero use `K`. At each
   positive size use the current reply and the smaller obligation. This
   yields [`Inv.Step`](Tetris/Invariant.bend) for `K` and `F.every_move`.
   The [all-moves example](Examples/Invariant.bend) gives the exact call.
   The bag size already supplies the rank. No numerical health score is needed.
3. A nonempty region with these replies certifies closure (M2). Prove
   `K(Game.empty())`, or prove finite safe entry and incorporate the entry
   stages. Apply [`invariant_plays_forever`](Proofs/Invariant.bend), the
   existing reduction R6, to obtain `Branches.InfinitePlay()` (M3).
4. For the **same explicit selector**, induct on input prefixes, including
   prefixes ending mid-bag. Apply
   [`first_loss_survival_zero`](Proofs/FirstLossSeries.bend).
   Every coefficient vanishes. [`first_loss_bank_from_zero`](Proofs/FirstLossBank.bend)
   gives a second route to the root. A separate Taylor recurrence is unnecessary.

For a fixed `K`, let `W[empty] = K`. For each larger mask define `W[R]`
as **all** valid boards satisfying the local reply condition into the smaller
`W` sets. Write `Bag(K) = W[full]`. The exact target is `K ⊆ Bag(K)`.
Any sound intermediate `J` implies this inclusion. Conversely, given the
inclusion, the exact `W` sets for the proper nonempty masks supply suitable
`J` sets. Only their *compact representation* is in question. This lets us
compare two methods on equal terms.

- **Refill only.** Restrict how `K` is described. Keep exact play between
  refills. This allows the most freedom for a given boundary description.
- **Every draw.** Also restrict how the intermediate `J` sets are described.
  Each check is one move deep. Failure here can be caused entirely by the
  intermediate restrictions. Share repeated board and mask obligations.
  If this method succeeds and exact refill-only play on the same boundary
  classes fails, stop and reconcile the implementations. The local
  certificate would itself witness the refill-only inclusion.

#### A decisive test for a feature set

Partition a fixed domain of valid refill boards by a feature map `f`.
Use nonempty classes only. Start both lists of retained classes at the
whole domain. For a list `X`, write `boards(X)` for the union of its classes.
Define two updates, each retaining only classes already in its own list.

```text
Lower(X) keeps class C if every B in C belongs to Bag(boards(X)).
Upper(X) keeps class C if some  B in C belongs to Bag(boards(X)).
```

For a given comparison, use the same winning condition and domain on both
sides. In capped tests enforce the cap after **every** move, including
intermediate ones. Run each update to equality or stop with a recorded bound.
For a restricted domain the comparison is with policies that stay in that
domain at every refill. The corresponding winning set lies between the
completed lower result and every sound upper iterate.

**Checked abstraction theorem.** With exact tests, the lower fixed point
is the largest closed union of these classes. The upper fixed point
contains every genuinely winning board in the chosen game. A closed
union contained in `X` cannot lose a member under the lower
update, by [choice monotonicity](Proofs/ProcessLaws.bend). The same
induction keeps every class intersecting a winning set under the upper
update. Finiteness supplies termination. Refining classes can only expand
the lower result and shrink the upper result as sets of boards.
A coarse closed union remains representable after a split. For the upper
bound, induct on the iteration. A finer target contained in the coarser
target makes each successful board a witness for its parent class too.
With singleton classes both updates are the exact refill iteration.

[ViabilityClasses](Proofs/ViabilityClasses.bend) proves these statements
for finite lists up to membership. Monotonicity means that enlarging the
target preserves any success. Each changing round removes at least one
class ID, so the initial list length bounds the number of changes.
`viability_refine_completed` compares results even when the two lists
stabilize at different times. [ViabilityGame](Proofs/ViabilityGame.bend)
instantiates the test with the actual seven-draw game and proves its
agreement with the all-moves boundary evaluator. The implication
`viability_game_survival` needs a concrete lower result containing empty.

[ViabilityTiming](Proofs/ViabilityTiming.bend) places a class test at an
intermediate cut between two monotone stages. A lower test may discard a
successful board when one peer fails. An upper test may keep a failed board
when one peer succeeds. Removing that cut and using the exact intermediate
target therefore expands the lower bound and contracts the upper bound
at each equal whole-bag depth. Keep the draw obligations in the intermediate
state. This argument compares mathematical operators. The native per-draw
loop updates all masks synchronously and has a different iteration clock.

| Observation at empty | What it establishes | Decision |
|---|---|---|
| Inside a checked lower fixed point | A sufficient invariant in this domain | Extract and independently certify replies |
| Removed by a sound upper step | No winning policy from empty in this domain | Retain the exclusion proof and revisit the domain |
| Lower excludes it, upper retains it | No closed union containing empty for this partition if lower elimination is exact. The game may still be winnable | Split the responsible classes |
| Lower unfinished and still retains it, upper retains it | Undecided | Report the bottleneck and preserve resumable work |

The maximality statement allows **all** unions of classes. Failure of a
bounded clause template rules out only that template if fully decided.
An interrupted lower iteration is generally an overestimate of its final
answer. Test closure independently before treating any candidate as safe.
A domain restricted to selected shapes or a particular opening changes the
question. Excluding empty there cannot refute the full game.

For the lower update, one exact witness board that cannot force the target
rules out its whole class for this partition. Preserve a losing draw and
all replies recursively until failure or exclusion from the endpoint set.
For the upper update, eliminating a class requires excluding **every** board
in it. A bad representative is insufficient. With the same concrete board
held fixed across all first draws, the best representative may pass even
when no policy connects the chosen representatives over time.

**How to refine.** Find a class where one board can force the common
target and another cannot. Keep the same mask, target and action set in
the two checks. Trace the failing reveal to a different landing, completion
of a row or exposed cell. Split on that fact and rerun both inclusions.
If the gap arose earlier, follow the recorded elimination reasons back to
the first such mixed class. A partition can separate states for proof
purposes without requiring the policy to ignore other visible details.

#### A known answer for the first review

On the 4 × 4 O, I control, group columns into two pairs. Require the two
columns in each pair to agree, and forbid a full row. In column words the
board is `[a, a, b, b]` with `a & b = 0`. Each row is empty, left or right.
This gives `3^4 = 81` boards including empty, out of `15^4 = 50,625`
boards without a full row. Holes are allowed.

A horizontal I fills its own new row, which clears and restores the board.
Place O on the lower pair, breaking the empty-board tie to the left. Both
placements preserve the pairs, and clearing removes all overlap. The lower
height cannot be four because that would require a full fourth row. If it
is three, the taller pair reaches four. O temporarily reaches five and
row four clears, leaving height at most four. A lower height of at most two
needs no rescue. This proves closure even if either piece is available on
every turn. At height three the same argument gives 27 boards.

These are sufficient regions. The 8,275 figure in step 0 concerns the
**largest** winning refill set of the two-piece game. A learner may find
an entirely different closed subset. Test the checker on the hand rule.
Withhold pair equality from the first discovery run, then offer it as a
feature if needed. A split on this one bit must retain the winning class
under either exact method. For a negative control force O to the taller pair on
`[15, 15, 0, 0]`. That move loses. A free selector must still be allowed
to choose the other pair. See the [finite check](STATUS.md#paired-columns-on-the-four-column-control).

#### When a refill rule needs fewer features

The same 4 × 4 game gives a strict separation. Use just **one Boolean
feature**, membership in a two-board set `K = {empty, X}`, where
`X = [3, 3, 15, 0]`. The policy still sees the entire board. The
partition restricts only how we describe membership in a proof.

| Start | Draw order | First reply and resulting board | Second reply and result |
|---|---|---|---|
| Empty | O, I | O at 0 gives `[3,3,0,0]` | Vertical I at 2 gives X |
| Empty | I, O | Vertical I at 2 gives `[0,0,15,0]` | O at 0 gives X |
| X | O, I | O at 0 gives `[15,15,15,0]` | Vertical I at 3 clears four rows to empty |
| X | I, O | Vertical I at 3 clears two rows to `[0,0,3,3]` | O at 0 clears two rows to empty |

Columns are zero-based. The second piece is forced by the bag. The
intermediate boards are distinct, so each visible turn gets one reply.
This proves refill closure in the reduced game.

Now require each `J[R]` to be a union of the **same two classes**. It
may differ by mask. Use all valid boards as the domain.

1. Entry forces the full-bag set to include K. It cannot include the
   other class because `[0,15,15,0]` has no safe O placement.
2. Every O from empty goes outside K. With only I left, the intermediate
   predicate must therefore include the entire other class.
3. That includes `[0,3,3,0]`. None of its five I placements reaches K.
   This contradicts step 1 at the next refill.

The same board feature therefore succeeds at refills and fails as a
per-draw membership language, even with different moves allowed on every
concrete board. This separates two proof methods. It establishes neither
a lower bound for all feature choices nor a result for seven pieces.
The [Rust check](STATUS.md#paired-columns-on-the-four-column-control)
also rejected all 32 per-draw assignments containing empty at refill.
Use this feature only in the dedicated comparison. For the discovery
test, withhold both known rules from the feature set.

#### Running the viability controls

From `proofs-bend/`, use the pinned compiler and the following checks.

```sh
make verify-viability-game verify-viability-replay verify-viability-split
make verify-viability-fixtures verify-viability-roof verify-viability-sharp
make test-viability
```

The [finite class examples](Examples/ViabilityClasses.bend) supply closed
models for the generic parameters required by the BendTT exporter.
The [game example](Examples/ViabilityGame.bend) checks the seven-draw
instantiation. The [geometry theorem](Proofs/ViabilityRoof.bend) imports
the landing, sprite, row and clearing proofs. The [two-draw witness](Examples/ViabilityHorizon.bend)
and [one-bit lower bound](Examples/ViabilitySharp.bend) import just the
[observations](Tetris/ViabilityRoof.bend) and their game dependencies.
Each has its own kernel check. The native regression target rebuilds both
executables and tests valid, malformed and mathematically incorrect tables.
Use `make viability-controls` to build just the executables.

```sh
v=../artifacts/viability
"$v/run" oi 1 draw lower classes > "$v/floor.txt"
"$v/check" oi 1 draw "$v/floor.txt"
"$v/run" ot cells3 refill upper summary
"$v/run" ot cells3 ranks > "$v/losing.txt"
"$v/check" ot cells3 ranks "$v/losing.txt"
```

[RunViability](Examples/RunViability.bend) accepts
`GAME FEATURE refill|draw lower|upper summary|classes|boards` or
`GAME FEATURE ranks`. Both games use four rows. `oi` has width four
and `ot` width five. [Features](Tetris/ViabilityPartition.bend) start
with the exact skyline. `holes` adds a single hole indicator. A mask
`1` through `7` adds one buried-gap flag per selected row, with bit zero
at the floor. `cellsN` retains the exact locations in those rows.
`concrete` retains the whole board. `paired` and `separation` are O/I
calibration partitions. The solver knows the remaining bag.

Tables use two space-separated decimal integers per line, sorted by ID,
with zero entries omitted. A board key packs four bits per column starting
at the left. A class ID depends on the feature map. The three bits in a
membership value are refill (1), O alone (2), and the other piece alone (4).
Only refill is used in refill mode. A summary reports board and singleton
counts, the empty board's bits and deletions by round. A 64-round cutoff
reports `UNKNOWN`. A surviving upper class alone proves no win.

[CheckViability](Examples/CheckViability.bend) imports no search code.
It reconstructs membership for every normalized board and independently
[replays](Tetris/ViabilityReplay.bend) both orders by padding inactive
columns and using the ten-column clear. A positive verdict requires
closure and empty at refill. For a negative verdict the class values are
natural ranks. From each concrete board, the player must fail to force
one bag into a board of at least its own rank. Thus some legal order
forces a loss or a strictly smaller rank. The [rank theorem](Proofs/ViabilityClasses.bend)
rules out a nonempty closed subset under that condition. Rank zero
means a bag cannot be guaranteed. The native search and replay share
piece geometry and the feature definition. Their array and file
implementations have no general equivalence proof to the list model.

#### Objectives in execution order

**First review.** Can the general method reproduce both known answers
above, discover a sufficient partition without either hand rule, and
detect exclusion on the negative controls? Bring back the rules, a proof
or a witness for each decision, and the smallest unresolved split. Defer
large standard-game searches until this comparison is understood.

**0. Establish the reference outcomes.** Pin the integration revision, engine,
bag encoding, action mapping and checker versions. Read the [symbolic solver
contract](#exact-safe-set-of-the-row-capped-game-c-symbolic) and compare
against independent explicit enumeration on the small cases. The existing
[run record](STATUS.md#an-exact-symbolic-solver-for-the-row-capped-game)
and the saved checks at revision `731e2d18` provide these targets.

| Columns × height, bag | Expected result | Purpose |
|---|---|---|
| 4 × 4, O and I | 8,275 winning refill boards, empty included | Positive control |
| 5 × 4, O and T | Empty fixed point after 28 iterations | Delayed negative control |
| 10 × 4, all seven | 2,923,245 survive one bag, 1,343 two, zero three | Real-width negative control |
| 10 × 20, all seven | [First](Proofs/ChainLink0.bend) and [second](Proofs/ChainLink1.bend) handoffs | Positive finite tests of real online decisions |

Check membership as well as counts wherever explicit enumeration is feasible.
The reference domain includes *all* boards without a full row inside the cap,
including odd occupancies. Keep reachability filters off for these comparisons.
Do not relabel reduced games as standard Tetris. Treat the existing solver as a
reference. Verify proofs independently in Bend. If a comparison fails, stop
at the first differing state, replay its draw, landing, clears and bag
update, and reconcile the models before learning anything.

**1. Test the first geometric hypothesis.** For a normalized 10-column
board of height at most seven, conjecture that the following features
decide whether any specified in-bounds hard drop stays within seven rows.

- Ten column heights clamped from below at three.
- Two flags, one each for rows five and six, indicating a vacant cell
  beneath an occupied cell in that column. Count rows from one.

Prove the drop can be truncated without changing overflow. An overflowing
piece touches no row below five. A buried gap cannot be filled on that
drop. Where the flag is false, the skyline determines the pre-existing
cells in the row. Row seven cannot have a buried gap. Count the newly
full rows and compare with overflow. Reuse the [skyline](Proofs/FirstLossSkyline.bend),
[clear](Proofs/FirstLossClearHeight.bend) and [frame](Proofs/Frame.bend) laws.
Handle the floor, walls, vertical I, simultaneous clears and a clear
that rescues temporary overflow. Compare against `Game.play` and Rust on
all 162 distinct placements per fixture, with rotation aliases checked
separately. Keep the two reachable same-skyline boards below as a
regression test. These column words are left to right, bottom bit first.
After the draws `L S Z J O T I | T J S`, both have mask 43. A has no L
reply within the cap. B has one, Rust rotation R270 in column 5 (zero-based).

```text
A = [127, 58, 104,  78, 115, 120, 31, 49, 120, 32]
B = [127, 34, 104, 126, 115, 120, 31, 49, 120, 32]
```

Both fail immediately if the next draw is O under the diagnostic cap.
For a replay from empty use Rust rotation degrees and zero-based columns
in draw order. Only the second J differs.

```text
L 90/6   S 90/3   Z 0/4   J 180/6   O 0/4   T 270/0   I 90/0
T 180/7  J 0/1 (A) or 270/2 (B)   S 0/1
```

**Pass** with a Bend proof, or **refute** with an exact pair sharing
the proposed features and disagreeing on the same action. Fall back to
the four complete upper rows, then the full board if needed. The compact
encoding has at most `4 × 5^10` codes. A bound on descriptions says nothing
about successor closure. Keep this lemma optional for the main proof.

**2. Determine what information is lost.** Prove the two class bounds and
their refinement property first on abstract finite sets. Calibrate them on
the controls in step 0. With singleton classes both answers must coincide
with the exact winning region. Test coarser partitions and record the first
iteration separating them. Begin the positive control with the exact
skyline, then add a flag for each row containing a buried hole. If these
cannot separate an implicated pair, split on the first cell that affects
a landing or clear. Repeat with the same features on the negative control.
Compare refill-only and per-draw constraints on the same partition.

For the 10-column geometric diagnostic, start at height seven. Test in sequence
the roof signature, the same signature plus occupied-cell residue and row
deficits, then the locations of holes exposed by a clear. Compare two boards
with the same signature and mask at horizons 1, 2, 3 and 7 draws. Distinguish
different next signatures, different viable moves, and different survival
answers. Only the last refutes exact survival prediction at that horizon.
For example, an O placed at either edge leaves the same four upper rows.
A vertical I in column zero then yields heights six and four. This already
refutes unique abstract successors. A full-board controller can still use
the abstraction for membership.

**Gate.** Seek a proper coarsening on the positive control that retains
empty with independently verified closure, and a sound exclusion on the
negative control. Compare certificate bytes and checked obligations with
the exact reference. If two successive refinements resolve no disputed
class on the entry or return path, switch to refill-only features or split
by the exact clear pattern. If useful classes shrink to individual
boards, prioritize a different feature family over larger searches.

**3. Learn a short rule while keeping a concrete verifier.** Start with
Boolean clauses over geometric predicates and the exact remaining mask.
A bitset per leaf may represent the 127 nonempty masks. For each visible
piece take the union of the supported source masks over legal replies,
then require coverage of all admitted masks containing that piece.
Prove the mask implementation agrees with direct enumeration, including
singletons and refill. Keep the full board available to the selector.

For a fixed per-draw candidate, search for a board, mask and available piece such
that every placement fails to reach the next predicate. Unroll the
finite placement set. Check initiation and validity separately. The
verifier must cover every admitted board, including unreachable ones.
On an exact witness, teach this constraint for that board and draw.

```text
admit(source) implies admit(successor_1) OR ... OR admit(successor_k)
```

Include every distinct successful legal reply with its correct next mask.
No replies means the source is forbidden. Retain the initial membership
constraint. For a fixed partition, start with every class enabled and
remove a source when a witnessed draw has no enabled successor. This
computes the largest assignment for the accumulated implications. Add
a witness only when it eliminates a candidate. Keep one deletion reason
per removed class. A witness against the current target still works as the
target shrinks. After a split or expansion, recheck that witness. This
limits retained reasons to the number of classes in one fixed partition.
If the initial class is eliminated the accumulated constraints conflict
with entry. A restricted formula learner may need a different assignment
even when the largest union exists. Try small decision trees if clauses grow.

**Gate.** First certify a nontrivial small-game invariant and reject a
missing reply, incorrect refill, illegal placement, false clear and empty
candidate. Next recover the two known finite handoffs on the real board.
Compare formula size, proof size, verifier cost and selector cost against
the existing tables. If discovery stalls, reuse the known handoffs as
positive *finite* targets and derive preconditions backward from their
endpoints. For each fixed placement, certify landing, exact clear mask,
compaction and top-out before pulling back cell requirements.

**First new standard-game target.** Find one symbolic description of
refill boards that contains the ten boards in [layer 2](Tetris/Chain.bend),
their reflections and additional boards. Certify a complete third bag
from the whole class. Fix the endpoint target before measuring success.
First require a valid board of height at most seven with cell count
congruent to 4 modulo 10, since layer 2 has 26 cells and the bag deposits
28. Use the full game inside the bag. Prior searches already found moves
from the listed starts. The new result must cover a larger class by proof.
Report which concrete starts pass, then check every extra board the
description admits. If the exact starts pass but the description fails,
split the class.
If even one required start fails, relax the target or replace that handoff.
Do not try to solve the previous [small-layer search](OBLIGATIONS.md)
again by increasing its width. A third bag validates composition only.

**4. Attempt renewal on standard geometry.** Before the full bag, try to
rediscover a closed region from empty on the 10-column O, S, Z subgame
without supplying the known family. Then check with that family supplied.
[Earlier searches](STATUS.md#calibration-the-search-tools-miss-small-families-that-are-known-to-exist)
missed this positive control. A failure only in discovery isolates a
learner problem. A failure on the supplied family requires a checker or
representation diagnosis first.

For the full game, try a symbolic union of refill regions, grouped by
occupied cells modulo ten. Seven pieces add 28 cells before clears, so the
phase from empty follows `0 → 8 → 6 → 4 → 2 → 0`. Prove five one-bag
inclusions, with the last returning to **any** member of the first region.
The arithmetic determines when a phase repeats. The board can change.
Compare with an unpartitioned predicate under the same budget.
Try the two known first-bag endpoints as entry targets, then allow
any certified entry from empty. A particular opening can lead to a dead end.
First test the five inclusions together. If one fails, propagate its
eliminated states backward around the cycle before reporting progress.
Separate successes with incompatible endpoint sets do not compose.

**Gate.** Demand a nonempty checked cycle of regions with all legal draws
covered. If there is a missing reply, locate the first unsatisfied class
and replay the complete obligation. If a fixed endpoint is the obstacle,
widen the target family. If temporary deterioration is needed, permit
separate intermediate predicates or a bounded recovery rank. Check both
safety and strict descent outside the core under the *same* action. Waiting
for a repair piece alone guarantees neither. If a height limit binds, relax
it while keeping the actual 20-row loss rule. Without a closed witness,
retain only proven exclusions and verified partial handoffs.

**5. Certify entry, closure and the runtime policy.** First check for empty
membership. Otherwise compute successive sets of boards that can force
entry into the core in one more bag. Preserve the earlier sets. Stop when
empty enters, exact equality proves there is no such entry to this core,
or the budget expires. In symbols, start with `E₀ = core` and take
`Eᵢ₊₁ = Eᵢ ∪ Bag(Eᵢ)`. Use the least entry index as a decreasing rank.
The union of entry layers and the core is then a single candidate `K`.
Recheck every obligation on this union. If entry fails, change the core
or allow a different opening. A closed core alone achieves only M2.

Produce a deterministic selector and prove its result using the real
`draw` and `play`. Use singleton candidate lists for that selector when
claiming it implements the witness. Check the exact Rust action mapping,
including the two vertical J rotation names, and demonstrate agreement
on successors, masks, lines and terminal behavior. Separate finite replay
from a general correspondence proof. Finish the two proof routes above.
Keep R6 separate from the explicit F1/F2 layer route. Changing the frontier
requires the [frontier gate](#the-frontier-gate) and its recorded rationale.

#### Execution and stopping rules

| Round | Scope and question | Initial compute limit per run |
|---|---|---|
| First review | Steps 0–2. Do the bounds agree on singleton controls, and do the two methods recover the known separation? | 1 core, 10 CPU minutes, 15 minutes wall, 2 GiB RSS |
| Second review | Step 3. Can a compact predicate and checked selector reproduce a known success? | 2 cores, 60 CPU minutes, 45 minutes wall, 4 GiB RSS |
| Renewal review | Steps 4–5. Can we close a family, then force entry? | 3 cores, 9 CPU hours, 4 hours wall, 8 GiB aggregate RSS |

Read existing large receipts first. These budgets apply to searches, not
to the pinned proof checks. Use a fresh directory under ignored
`artifacts/viability/` for each run. Record the revision, assumptions, feature and
action definitions, command, time, peak RSS, disk use, covered obligations,
predicate size, proof bytes, certificate digest and terminating reason.
Stop before disk exhaustion. Save the smallest replayable witness and the
last complete checkpoint. Report exact exclusions, verified witnesses and
unknowns separately. At each review, proceed only with a concrete new
certificate, a falsified hypothesis or a diagnosed resource limit and
a specific cheaper test. Use the next run to test that change.

Build new proof definitions and native checking in Bend. Keep game
predicates in `Tetris/`, reusable laws in `Proofs/` and concrete controls
in `Examples/`. Use the frozen game for standard play. Separate reduced
games from it. Reuse the
[existing decision diagrams](#exact-safe-set-of-the-row-capped-game-c-symbolic)
for comparisons. If a Boolean query becomes too large, split by bag mask,
piece and exact landing or clear case, sharing successor formulas. Verify
that the cases exhaust the domain. External solvers may suggest witnesses
or proofs. A timeout, a solver verdict without an independently checked
proof, or an unchecked translation cannot discharge a Bend obligation.

Use `make proof-index` before adding laws. Register new entries and run
focused checks, negative controls and `make test`. Run `make frontier-only`
near the frontier and `make frontier` before claiming a leaf. Report
`--verdict` separately. [R6](STATUS.md#any-invariant-preserved-by-one-bag-gives-infinite-play)
keeps the symbolic universe abstract during checking. Test the fixed-selector
bank route early with [`first_loss_kernel_zero`](Proofs/FirstLossSafety.bend)
before relying on it as an independent kernel path. No proof should
materialize that universe. Preserve the frozen game and root.

The relevant methods are [safety-game learning with existential and universal
counterexamples](https://arxiv.org/abs/1901.06801), [abstraction and
refinement for safety synthesis](https://arxiv.org/abs/1407.5961) and
[template-based SAT synthesis](https://arxiv.org/abs/1311.3530). The
geometric hypotheses, partitions and test budgets belong to this project.

### Frame laws

`Tetris/Frame.bend` (alias `Frame`): `col(board, k)` projects column k,
`outside(column, width, k)` says k is not one of the columns
`column .. column + width - 1`, and `clip` cuts a window at the right
wall. `Proofs/Frame.bend`: `merge_outside`, `put_window_frame`,
`merge_window`, `merge_window_fit`, `merge_reads_window`,
`shape_width_cells`, `place_window_tail`, `play_no_clear`,
`collapse_cols`, `full_rows_cols`, `play_frame`. Use `play_frame` to
show that a move in one group of columns leaves another group alone
when no row completes, and `collapse_cols` for what a clear does to it.

### Finding a law

`make proof-index QUERY=word` lists laws by name, by their `Guarantees`
text and by their statement. The index also lists laws whose body is a
`def` of the same name in the same `Proofs/` file, with their statement;
that covers every proof file added since the family reduction.
`make proof-index-test` runs its self-test.

### Passing `--verdict`

The proven kernel needs a value for every `~` parameter. A law with a
`~` proof parameter (`~covers`, `~implies`, `~lists`, `~inside`,
`~invariant`) passes `--verdict` only if the same file, or one it is
checked with, holds one closed instance of the law; see
`empty_bank_instance` in `Proofs/BoundaryFamily.bend`. The kernel has a
fixed fuel: a table check must be split into short runs of entries
(`check_take_drop` in `Proofs/StrategyTable.bend`, used by
`Proofs/ChainLink0.bend`). `Proofs/Chain.bend` does not pass yet.

### Wiring a family into the root

`Proofs/FamilyEntry.bend` gives the form the frontier uses:
`closed_family_plays_forever(~cands, ~rest, closed)`, where the family is
`Boards.insert(rest, G.empty())`, the family test is `Boards.has` on it
and the member list is `Boards.boards` of it. `wins_same_draws` transfers
`F.wins` between two states with equal `P.node_valid` and equal draws.

Laws with `~` parameters are re-checked for every instance with the
concrete arguments substituted. In such a law, never prove an equation
between `F.wins` or `F.closed` terms by `{==}`, and never `%`-rewrite
inside one: with a concrete candidate list the checker normalises the
whole search. The same happens when two `F.closed` terms differ only by
an unfolded definition, such as a board list and the join it stands for:
write both the same way. State the step on abstract states or Booleans and combine
with `Equal.trans`.

### Mirror maps for symmetry reductions

`Tetris/Mirror.bend` (alias `M`) packages the left-right mirror:
`M.board`, `M.piece` (S with Z, L with J), `M.mask`, `M.state`, `M.turn`,
`M.outcome`, `M.drawn`, and `M.move(piece, move)`, which mirrors a fitting
column and keeps one that does not fit. `M.moves(piece, list)` maps a
candidate list in order. `Proofs/Mirror.bend` has the involutions and
`play_mirror`, `draw_mirror`, `valid_mirror`; `Proofs/MirrorFamily.bend`
has `wins_mirror` under `Commutes(~cands)` and `Invariant(~mem)`. To use
`wins_mirror`, supply a candidate function with
`cands(M.turn(t)) == M.moves(M.current(t), cands(t))` and a family test
with `mem(M.board(b)) == mem(b)`.

### Independent hole variations at a bag boundary

A shared online reply can cover several physical boards. The producer
starts from a full seven-piece bag, chooses one placement for each
possible reveal, and advances all boards with that placement. Its
synchronized mode requires the same landing shift and exact physical
row-clear mask on every board. Its independent mode permits both to differ.
The separate replay checks every draw and placement on every board
through the game, verifies complete reveal coverage and enforces
the settled height and hole caps. A replay accepts only after the
specified number of bags.

The [landing law](Proofs/BagFamilyLaws.bend) proves that equal column
heights in the placement window give the same landed sprite. The
row laws handle independent column alternatives. A row is full on
every variant if both options in every column have the cell. It is
full on some variant if every column has at least one option with
the cell. Comparing these two results locates variant-dependent
clears. The per-row test uses work linear in the number of columns
even when the number of boards grows exponentially. The column
product law applies the common sprite and common row filter to
each option once. Selecting variants after that update yields the
same columns as selecting a concrete board and updating it. The
current search still replays explicit boards for envelope checks
and future moves.

Run the probe from this directory.

```sh
make bag-family
../artifacts/bag-family/probe one 1 6 1 8 9
../artifacts/bag-family/probe independent 1 6 1 8 9
```

The five input values are zero-based gap start, gap width, fill
column mask, and the two varying columns. Each varies independently
between masks 5 and 6. These are the two ways to place one hole
below a column top at height three. Mode `one` checks one synchronized
bag, `merge` requires one common settled board at the end of that bag,
`two` checks two synchronized bags, and `independent` checks two
bags allowing different clears. Mode `separate` gives each variant its
own two-bag search. A shared policy here observes the reveal prefix and chooses the same rotation and column for every
variant at that prefix.

### Empty returns and the last draw

A hard-dropped S or Z cannot leave an empty board. In every
orientation, one occupied piece column ends below the piece's
highest row. The hard-drop translation puts the old cells in
that column below its lowest incoming cell. The highest piece
row therefore has a gap in that column and an occupied cell in
another column. Clearing full rows preserves that partial row.

Consider a height-one return query starting at a fresh bag, with
a deadline at the end of bag `B`. If the final occupancy residue
is zero modulo ten, a height-one return at that deadline must be
empty because a settled board cannot contain a full row. For any
branch that has yet to return when the final bag starts, the
adversary can save S for its last draw and prevent that return.
A guaranteed return by bag `B` is then equivalent to a guaranteed
return by bag `B − 1`. The reduction assumes the target accepts
earlier exhausted-bag boundaries and the adversary controls the
order of the final bag.

#### Height-one renewal obstruction

Every completed bag adds 28 occupied cells before clearing. Each
cleared row removes ten cells. From an empty game, the occupied count
at a bag boundary therefore cycles modulo ten through 0, 8, 6, 4,
and 2. A settled height-one board has fewer than ten occupied cells,
so its phase determines the number of occupied floor cells.

| Floor cells at the next bag boundary | Adversarial restriction |
| --- | --- |
| 0 | Save S for the final reveal. |
| 2 or 8 | Reveal I and then J. The remaining five-piece suffix has no predecessor into the corresponding floor family. |
| 4 or 6 | Reveal I first. The remaining six-piece suffix has no predecessor into the corresponding floor family. |

The inverse checks cover every settled board within six rows and two
holes at the suffix cut. An empty inverse means the adversary can
prevent entry into the floor family regardless of the player's
earlier placements. The next bag's occupancy residue is fixed by
the previous residue, so the adversary can repeat the argument at
each boundary. The [checked status](STATUS.md) records both engines'
coverage.

### Covered holes and the row-clear budget

A row containing a cell above a covered hole must clear before a
height-one return. While the cell survives, a hard drop cannot put a
piece cell into the hole below it. The hole row cannot clear while the
hole stays open. Clears of other rows preserve the relative order of
the blocker and the hole. A row-clear lower bound must therefore count
the missing cells of every blocker row, even when it excludes one
eligible row that could survive the return.

### Backward layers for opening targets

A fixed terminal catalog gives an exact finite-horizon goal after the
first bag. Build the preceding layers by enumerating legal placements
that land in a target layer. Group predecessor moves by the complete
board and the remaining bag. Admit that state when its group has a move
for every piece in the bag. Replaying a policy from the actual empty
board checks entry into the resulting family.

A costed variant assigns zero to independently verified terminal
boards and one to provisional boards. At each state, for each legal
draw, take the minimum successor cost over its legal placements. Sum
the minima across draws. A draw with no eligible placement excludes
the state. The resulting cost counts the legal histories under the
selected policy that still require endpoint verification. Zero cost
gives the same admitted states as the backward check using only
verified targets.

## Board codec snapshots

The codec has a build stage and a configured query stage. A key consists of
`TetrisConfig` (board width and playable height), `MAX_ROWS`, and
`MAX_NUM_HOLES`. The supported geometry is 1–14 columns and
`2 ≤ MAX_ROWS ≤ playable height ≤ 28`. The codec's board is a word of
exactly `columns × MAX_ROWS` bits. Its order matches the Rust reference
crate at `34c8be5f`: columns left to right, each column top to bottom.
A `BoardId<key>` carries the complete tuple in its type. Persisted ranks
also need the exact snapshot or rule version that assigned them.

`Tetris/BoardCodec.bend` builds a counted binary decision table from a
pure board predicate. A zero decision occupies the first interval of IDs.
A one decision adds the zero child's count to the suffix rank.
`BoardCodecLaws` checks rule agreement, every stored count, both range
checks, and both inverse laws for arbitrary finite counted tables.
`CodecCatalogLaws` checks that precomputation supplies the exact valid
requested keys, that a selected table is the specified build for its key,
and that the specialized typed API inherits both inverse laws.

`make codec-snapshot` compiles a Bend generator and emits a checked
`../artifacts/codec/Generated.bend` with literal table slots. A caller
selects a generated slot by its complete key at specialization time. For
the fixture with two columns, twenty playable rows, height two, and one
hole, the query expressions are

```bend
Codec.encode(~Generated.key_c2_p20_r2_h1(), ~Generated.slot_c2_p20_r2_h1(), board)
Codec.decode(~Generated.key_c2_p20_r2_h1(), ~Generated.slot_c2_p20_r2_h1(), id)
```

The generated module contains literal table roots and no builder calls.
Bend's template substitution alone can leave a closed builder expression
in the native query path. Use a materialized slot for this separation.
The supplied example emits two small tables of three and five boards.
The first concrete rules cover full rows, internal empty rows, target
hole count, and the cell-count modulus. The builder enumerates bit words
and serves as a reference for a future reduced decision graph. The full
Rust exclusion language, large-scale table generation, packed native
storage, and the bridge from raw engine boards remain open.

### Reachability sampling

The [predecessor scan](Tetris/CodecReachability.bend) takes a target board
and a parent height cap. It enumerates the inverse grid using one
in-bounds placement per distinct shape and horizontal position.
The completeness proof transports replay to the equal-shape
representative. The grid includes all relevant line-clear masks.
The scan replays each qualifying parent with the Bend game kernel. A qualifying parent has no full rows
or internal empty rows and fits both the supplied cap and the playable
height. The scan ignores bag restrictions, so a missing parent can
exclude a board even under relaxed draws. A found parent shows a single
drop and leaves the history from empty unresolved.

The [reachability laws](Proofs/CodecReachabilityLaws.bend) connect scan
failure for a nonempty board to the impossibility of a history from empty.
At cap 20, all successful histories supply the required parent invariants.
At a lower cap, the histories must satisfy that cap at every parent.
Neither claim assumes the target hole budget held on earlier boards.
The [five-row control](Examples/CodecReachability.bend) checks an actual
clearing drop down to a four-row layout whose scan has no capped parent.
For any normalized board with contiguous occupied rows and height 1–19, a geometric
one-drop predecessor can be made by adding a row above the board with a
four-cell gap that overlaps a top cell. The top cell supports a horizontal
I that completes and removes the extra row. This local construction
explains why counting one-step exclusions cannot give the full reachable
count below the top row.

Run `make codec-reachability` to compile the probe and run the capped
negative, reachable O-piece, and full-height controls. The full-height
control checks that the 10×20 two-hole wide codec still assigns an ID
to a board with no predecessor even at cap 20. Run
`../artifacts/codec/reachability/sample` from this directory for 4,096
uniform draws with replacement from the 10×4 two-hole ID range. The probe
rejects out-of-range random words before reducing them modulo the capacity.
The CSV records each drawn ID and whether a parent was found at cap 4,
only at cap 20, or at neither. The empty board has a separate result.
The `smoke` argument runs 64 draws.

The [roof-height laws](Proofs/CodecRoofLaws.bend) bound the successor
height in each column touched by the landed piece by that lane's
pre-clear height. Row deletion cannot raise a column. Hard drop
puts the lowest landed cell at or above the old column height,
so the merged height is the landed lane's height. If the ceiling
row has two occupied runs separated by a gap, a previous law forces
zero clears and the new height equals the landed lane's height.
That equality gives a way to infer a candidate's landing shift from
one touched column. The law also holds for actual placements other
than the last move of a complete history.

`make codec-roof-survey` uses 1,024 seeded draws per 20-row key and
reports the admitted population and the number with no full-height
predecessor. When all columns have height at least 16, it also
replaces the bottom 11 rows with a single solid strip in the first
column, then compares the scan result. The report lands in
`../artifacts/codec/predecessor-survey/roof.csv`. The comparison
tests the idea of grouping layouts by the top nine rows. Preserving
predecessor results for all lower completions still needs a proof.
For the gapped-ceiling subset, the zero-clear result gives a smaller
candidate representation. A local shape test can use each column's
height, its top filled run through five cells, and whether the shape
would land on the floor. A dropped lane with `k` consecutive cells
requires at least `k` cells in the top run, and support in that lane
requires either the floor or a further occupied cell immediately
below the run of `k`.

The [local filter](Tetris/CodecRoof.bend) uses the actual shape
catalog and landing routine. It infers the shift from the highest
occupied cell in the first touched column. For that shift it requires
the sprite to occupy the top of each touched column, erases it from
the local four-column window, and checks that hard drop from the
erased window would land at that same shift. The
[local exclusion laws](Proofs/CodecRoofLocalLaws.bend) show that
every legal arrival at a gapped ceiling supplies a candidate and
that no legal history from empty reaches an excluded board. The
test relaxes whole-board predecessor constraints. The survey prints
`local_exclusions` and fails if an excluded sample has a parent
in the full-height replay scan.

The [fit-only filter](Tetris/CodecRoofFit.bend) keeps sprite containment
and exact lane heights at the inferred shift. It omits the contact
condition. The [fit laws](Proofs/CodecRoofFitLaws.bend) prove that every
original candidate still passes this test, so a gapped-ceiling board
with no fit cannot arise from any successful history from empty. The
filter allows all column heights. The next counting experiment can
group boards by the information needed for fit alone.
The [fit profile laws](Proofs/CodecRoofFitProfileLaws.bend) prove that
height and four top cells determine every fit. A checked vertical-I
witness distinguishes columns with the same height and top three cells.
At height at least 16 the fixed top eight rows contain the full summary.
The existing guarded column representatives also preserve canonical fits
and leave the original byte available for hole and parity weights.
The [right-edge laws](Proofs/CodecRoofFitEndLaws.bend) verify that a
canonical shape can be checked as soon as its last occupied column
appears in a rolling window. Padding left of the board cannot create a
fit. This permits earlier rejection while counting completions.
The [guarded-window laws](Proofs/CodecRoofFitEndClassLaws.bend)
also transport the existing column-class evidence through the same
shift and zero padding. A checked representative can therefore be used
directly at the right edge for every canonical shape.

The [upper-row laws](Proofs/CodecRoofProfileLaws.bend) prove two
parts of the profile reduction. Equal-height columns with the same
upper slice give the same fit result for a sprite contained in that
slice. After erasing a sprite, the same slice also determines the
comparison of the remaining height with a contact height strictly
above the cut. The [packed lane laws](Proofs/CodecRoofBandLaws.bend)
verify those bounds for every landed canonical lane. The
[window law](Proofs/CodecRoofWindowLaws.bend) preserves the actual
candidate decision, including the minimum of the four lane distances.
The [board law](Proofs/CodecRoofBoardLaws.bend) preserves the actual
exclusion decision on a playable-height board when each column keeps
its height and the five bits immediately below that height, including
the highest occupied bit. This covers every piece, rotation, origin,
and the ceiling-gap check. The [first-gap laws](Proofs/CodecRoofRunLaws.bend)
cover each canonical lane at a valid shift. A gap inside a landed lane
forces both fit tests to fail. If the gap lies below the lane, the slice
starting at the gap determines both fit and the distance comparison after
erasure. The link from the executable capped-run reader to these premises
and the whole-board transfer remain open.

The [fixed-profile counter](Tetris/CodecRoofCount.bend) accepts a
column profile and optional fixed-one and fixed-zero masks for each
column. A profile fixes all cells above its height, its top occupied
run, and the first gap if the run stopped before five cells. Below the
maximum column height, each row with `a` fixed ones and `f` free
cells contributes a binomial weight for each population `a + k` that
is positive and below the width. A rolling table multiplies these
row polynomials. It uses one coefficient index for occupied cells,
because holes are the sum of column heights minus occupied cells.
The [count laws](Proofs/CodecRoofCountLaws.bend) check the row gate,
coefficient generator, hole identity, and terminal selection. Run
`make codec-roof-count` for exhaustive 4×4 comparisons and an
independent closed-form 10×20 count with a fixed-bit split. The
global sum over excluded profile words and the native array
correspondence remain open.

For the 10×20 roof counter, restrict the exclusion to boards
whose ten column heights are all at least 17. The [upper-eight law](Proofs/CodecRoofTopLaws.bend)
uses the board summary proof to show that the actual exclusion
only observes those eight physical rows. The lower twelve rows
use the same structural factors for a given prefix across all
of those profiles. Their hole count is 120 minus
their occupied cells. The [segmented counter](Tetris/CodecRoofBandCount.bend)
builds those lower coefficients once from the prefix's fixed cells and
combines them with supplied upper multiplicities. It charges each upper
group's holes before selecting the lower population, enforces the shared
cell residue, and multiplies wide counts in 11-bit chunks. The
[band budget laws](Proofs/CodecRoofBandBudgetLaws.bend) check hole addition
and the terminal test. The [band arithmetic laws](Proofs/CodecRoofBandCountLaws.bend)
check the exact product value. `make codec-roof-count`
compares the join against exhaustive 4×4 enumeration and wide
closed-form counts. The [bounded upper counter](Tetris/CodecRoofUpper.bend)
interprets a column-major, top-first prefix as fixed masks. It
walks the compatible upper bytes and groups accepted tuples by
holes and cell parity. The [rolling scan](Tetris/CodecRoofFrontier.bend)
compiles the original canonical moves by origin. A branch ends as soon
as a finalized window supplies a roof candidate. The last three windows
are checked with right-wall padding. The cursor holds only the last three
columns, the ceiling run state, row coverage and intersection, holes,
and occupied-cell parity. The [frontier laws](Proofs/CodecRoofFrontierLaws.bend)
verify exact origin plans, equivalence of the whole rolling scan, and the
ceiling run test. The lower table supplies the multiplicity for each group. It returns a deferred result if the
upper Cartesian product exceeds its leaf allowance. The upper
[partition law](Proofs/CodecRoofUpperLaws.bend) checks that visiting
sequential groups preserves the native accumulator. A direct
full-board enumeration confirms the supplied nine-column fixture.
The [merge counter](Tetris/CodecRoofMerge.bend) keeps two bounded
layers indexed by geometry. Each key contains the last three
[roof column representatives](Tetris/CodecRoofClass.bend), the
ceiling run state, and both row summaries. Each entry carries [sparse weights](Tetris/CodecRoofWeights.bend)
by hole count, with an even and an odd cell count in each bin.
Appending a byte shifts the hole charges and swaps the parity
lanes when its occupied-cell count is odd. The original byte
still supplies row observations and charges. The
[geometry laws](Proofs/CodecRoofMergeLaws.bend) check key
equality and the window, successor, parity and terminal
projections. A representative keeps the column height and up to
five consecutive occupied cells from the top. The guard compares
lane fit and, for a fitting lane, the remaining hard-drop distance
against the proposed shift. It checks all eight canonical lane
masks and shifts from zero through 32, and keeps the original
column if any check disagrees. The [class laws](Proofs/CodecRoofClassLaws.bend)
show that these observations preserve the canonical candidate test
on any four-column window. [Choice grouping](Proofs/CodecRoofGroupsLaws.bend)
runs that placement test once per representative. The group
retains each original byte and its label-specific contribution.
A rejected group's fuel charge equals its number of original
choices. The [coefficient laws](Proofs/CodecRoofWeightsLaws.bend) check that an
equal-key merge adds every coefficient and that a column shift
moves exactly the expected weights under the hole cap. A hash
collision requires a probe. A full table, exhausted probe
budget, exceeded bin budget or exhausted transition budget
returns `Deferred`. Peak keys and bins are reported per layer.

`make codec-roof-count` exercises native merges, collisions, budget
cutoffs, and the direct prefix fixtures. The runner also accepts
`three`, `four`, `five`, `six`, `six-zero`, `six-one`,
`seven`, and `root` for the 10×20, 85-hole key. Each prints the
count or deferral, transitions, peak keys and peak bins.
The separate `root-full` mode uses a depth-20 table, up to
eight bins per slot across each layer, and two billion transition
units. If it completes, the runner compares the structural and
retained capacities and reports their fixed-width ID sizes. The
six-column fixture fixes 120 bits,
and its two child modes fix the next bit. Full array and prefix
correspondence remains open for this counter.

The [prefix and mask laws](Proofs/CodecRoofPrefixLaws.bend) connect
the native fixed-cell masks to direct top-first cell observations
across all columns. Splitting a mask at the lower band leaves
exactly the shifted upper constraint. The same laws verify the
forced and free counts passed to the lower coefficient builder.
Intersecting upper masks filters the existing option lists while
preserving surviving order and weights. The row-correction
schedule applies that restriction independently to each column.

The [row-correction counter](Tetris/CodecRoofBound.bend) uses the
same weighted geometry transitions without retaining the upper
row summaries. It keeps the ceiling and predecessor tests. A
masked pass can require a particular upper row to be empty or
full, including under an existing bit prefix. Lower-row
coefficients come from the original prefix.

The `roof-bound` runner counts the relaxed domain and both bad
classes of every upper row. Their summed mass may double-count
a board failing two rows. Subtracting the sum therefore gives a
conservative lower bound. The [union and partition laws](Proofs/CodecRoofUnionLaws.bend)
check this argument and the induced interval on retained capacity.
The `roof-exact` runner recurses through the seven rows below the
ceiling, applying the exact one-row subtraction inside the remaining
constraints. The ceiling is already mixed by the separated-run
requirement. Prefix masks can already rule out a uniform row.
A fixed occupied cell makes its empty-row penalty zero, and a fixed
empty cell makes its full-row penalty zero. The adaptive counter uses
direct enumeration for up to 1,024 upper-byte assignments within the
caller's allowance. It tries the merge table with row summaries for
products up to 65,536. Larger products and merge deferrals use row
correction. An incomplete masked pass propagates its result without
returning a count. The [native correction law](Proofs/CodecRoofCorrectionLaws.bend)
gives the exact wide coefficient of the mixed-row class when the
relaxed, empty, and full receipts count the same underlying domain.
It proves the penalty fits the relaxed count and the returned digits
fit the counter's representation.
The [histogram deposit law](Proofs/CodecHistogramLaws.bend) relates
`CodecRowSweep.add_mass` to a single leaf update at the array's
masked address. It also returns the original array and the bin's
old value as observed by `Array.get`. This is the local operation
shared by the upper histogram and lower coefficient transfer.
The [upper deposit laws](Proofs/CodecRoofUpperLaws.bend) bound all
240 native upper-byte choices to seven holes per column. They
follow the actual cursor and verify that an accepted word with up
to ten bounded choices has an exact in-range hole and parity
address and deposits one unit in its masked leaf. The
[masked deposit law](Proofs/CodecHistogramMaskedLaws.bend) identifies
the exact equality test for observing an update on a perfect tree,
including wrapped indices. It reduces to ordinary index equality
for in-range addresses. The
[raw word count laws](Proofs/CodecRoofRawCountLaws.bend) prove that
every read of the actual depth-first upper enumeration gains the
sum of the accepted raw byte-word completions routed to its bin.
The proof follows the initialized or prefilled histogram, preserves
its depth, and adds one per accepted leaf across the whole schedule.
The [forward count laws](Proofs/CodecRoofForwardCountLaws.bend)
regroup the same completions by column. The count preserves the
multiplicity of different words that reach the same cursor. Since
upper hole charges only increase, it can discard every over-cap
cursor as soon as that cursor is reached. The terminal sum of this
forward recurrence equals the actual direct histogram at any bin.
The [forward projection laws](Proofs/CodecRoofForwardProjectionLaws.bend)
prove the equality for the compiled sequence of raw and representative
checks. Each stage of the representative recurrence returns the mapped
raw cursor list in the same order and with the same multiplicity.
The terminal projection preserves the hole and parity address and the
compiled right-wall decision. The prefix specialization uses the
production ten-column masks, canonical piece catalog and 33 shifts.
This supplies a reference histogram on the geometry used by the
weighted merge. The [backward-to-forward laws](Proofs/CodecRoofForwardScoreLaws.bend)
prove that the score summed over full cursors equals the forward terminal
count for an exact hole/parity label. They preserve each original byte's
contribution through the geometry projection, cap check, and modular
parity update. The direct recursion takes the column mode and remaining
schedule as ordinary arguments. Its initial-state specialization uses
the production 33-shift representatives.
The [small array laws](Proofs/CodecArrayAddressLaws.bend)
verify the production depth calculation through 201 slots. A symbolic
proof covers native mask-and-descent addressing through depth 31,
including all supported merge depths. An in-range address keeps its
exact numeric position. Two in-range addresses reaching the same leaf
of a perfect tree have equal numeric positions. The allocator supplies
the perfect-tree witness and its native size agrees with the model.
Native sets and deposits preserve that witness.
The [merge layout laws](Proofs/CodecRoofLayoutLaws.bend) give the
production layout's exact capacity and low-bit mask. The seed,
initial insertion and wrapped collision probe use the checked
address operations at every supported merge depth. The bound holds
even for an arbitrary native input to the next-probe operation.

The [native read-after-write laws](Proofs/CodecArrayUpdateLaws.bend)
describe `Array.set` and the production histogram deposit at any
read and write addresses. They check both native reads, preserve
table width, and reduce the value change to whether the two
masked routes select the same leaf. The proof uses an immutable
tree view of the array. Production reads and writes reuse their
existing affine array operations.

The [representative geometry laws](Proofs/CodecRoofRepresentativeLaws.bend)
connect the native geometry groups to the raw upper bytes. The initial
cursor is fixed by the mapping. Mapping a raw successor gives the
same complete cursor as advancing the mapped predecessor with the
byte's representative. The original byte still supplies row
observations, hole costs and parity. The class observation law lifts
from one canonical shape to each interior list built by
`Frontier.assemble` and to its three right-wall checks. These
placement and terminal equalities hold when at least 33 shifts
are checked, including the production bound of 33.

The merge counter tracks the inclusive first and last occupied
addresses of each hash layer. It scans that interval in ascending
order. The [occupied-span laws](Proofs/CodecRoofSpanLaws.bend) check
the actual insert and replacement metadata, and prove equality of
the full and bounded native scans given read witnesses for the
open ends and the interior. That equality includes all budget
cutoffs and remaining fuel. The [span write laws](Proofs/CodecRoofSpanWriteLaws.bend)
give open reads for fresh and seeded layers. A successful insertion
preserves the open read at any in-range address outside the widened
span. A coefficient replacement preserves that read when it updates
an address inside the existing span. The [insertion proof](Proofs/CodecRoofSpanInsertLaws.bend)
uses a reusable certificate of the input layer's outside-open reads.
The proof follows the complete bounded probe loop, including
wrapping, with the actual native reads. It establishes the open
read at an arbitrary in-range address outside a successful result's
span. The loop is generic over coefficient addition at compile time,
and the counter instantiates it with `Weights.add`. A whole-table
certificate is checked for the actual seed and for any successful
insertion under the input invariant. Successful insertions also
preserve the perfect array shape and span bounds. This supplies
the invariant for the next offer. The [certified scan laws](Proofs/CodecRoofSpanScanLaws.bend)
derive the leading and trailing open reads from this certificate
and recover the actual interior sequence. They prove that
`scan_layer`, including its grouped choices, agrees with scanning
every slot in order. The equality covers the whole metered result,
including fuel and table cutoffs. The [destination laws](Proofs/CodecRoofLayerLaws.bend)
supply the complete invariant for fresh and seeded layers. They
also prove that a grouped scan into a certified destination
preserves the invariant when it returns a layer. The proof
covers the production scan with coefficient addition as a
compile-time template. The [relaxed merge laws](Proofs/CodecRoofMergeLaws.bend)
also check that for a fixed representative column, a byte's ceiling bit
determines the entire next relaxed key. This identifies the safe grouping
key for relaxed counting. Choices with equal ceiling bit, hole charge and
cell parity enter the same geometry key and the same coefficient bin.
The [continuation score law](Proofs/CodecRoofStageScoreLaws.bend)
checks that equality through the shared placement gate and capped charge
update for any future score and source label. The [charge count laws](Proofs/CodecRoofChargeFoldLaws.bend)
check the multiplicity of the actual grouping pass and the total number of
original bytes. The [spectrum laws](Proofs/CodecRoofChargeScaleLaws.bend) check
that the coefficient scale and capped shift multiply weighted observations
by that multiplicity, using the native factored scale. The
[emission laws](Proofs/CodecRoofChargeEmitLaws.bend) give the actual
layer and histogram updates under the additive and range premises.
The [native expansion laws](Proofs/CodecRoofChargeExpandLaws.bend) carry
these observations through the charged choice loop for one source slot.
The [reference agreement](Proofs/CodecRoofChargeReferenceLaws.bend) replaces
the grouped sum with the original-byte sum under exact digit scaling.
The [intermediate scan laws](Proofs/CodecRoofChargeSpanLaws.bend) lift the
equality across the actual occupied source span and recover the whole-source
continuation recurrence when the source layer is ready. The same scan
preserves readiness for subsequent stages. The [support laws](Proofs/CodecRoofChargeSupportLaws.bend)
carry the seven-hole increment through native reads and writes, and the
[terminal laws](Proofs/CodecRoofChargeTerminalLaws.bend) identify each
selected histogram bin with the original-byte sum. The
[charged scheduler laws](Proofs/CodecRoofChargeScheduleLaws.bend)
compose these results through the actual masked schedule and seed.
Every completed bin agrees with the relaxed backward count under exact
coefficient addition and scaling.

`Bound.corrected_charged` is the opt-in row-correction counter using this
grouping. It uses the same prefix guards, row correction, hash table
traversal and capacity limits as the plain counter. It consumes logical
fuel in units of the original choices and can defer at a different point
in a partial scan. The default adaptive counter still uses the checked
plain scan. The [lower-join law](Proofs/CodecRoofChargeReceiptLaws.bend)
connects the charged scan's spectrum to the physical masked population
through the production join and prepared lower table. It uses exact
arithmetic premises and retains the original cutoff counters. The same
[receipt entry](Proofs/CodecRoofChargeReceiptLaws.bend) verifies the
physical value of each exact result on both mask outcomes, including
zero when a column has no options. Run `make verify-roof-charged-join`
for the composed proof.
The [multiplicity laws](Proofs/CodecRoofChargeLimitLaws.bend) bound each
native scale by the number of original options, at most 240 in a masked
column. The [digit laws](Proofs/CodecRoofChargeDigitsLaws.bend) reuse one
checked traversal for hole support and digit normalization. Given
normalization for native scaling, addition, and the seed, the initialized
scheduler returns normalized terms whenever it completes.
The [empty-column law](Proofs/CodecRoofRelaxedEmptyLaws.bend) gives exact
zero for the separate mask guard. The [correction law](Proofs/CodecRoofRelaxedPopulationLaws.bend)
lifts canonical charged leaves through the actual seven-row traversal
at a symbolic positive quota. The [native normalization law](Proofs/CodecRoofChargeMeasureDigitsLaws.bend)
instantiates the concrete arithmetic and checks the full production
masked measure, including its lower join and empty-option guard. Run
`make verify-roof-charged-digits`.
The [charged prefix guard laws](Proofs/CodecRoofChargeRouteLaws.bend)
carry a canonical prepared receipt through the actual length and key
dispatch at a supplied quota. The overlength branch returns unsupported.
The [composed correction laws](Proofs/CodecRoofChargedCorrectionLaws.bend)
combine actual masked values and normalization with the verified seven-row
traversal. Every exact result has the configured canonical digits and the
same physical model as the ordinary correction. The public
`Bound.exact_charged` counter uses grouped correction for large products
and after a deferred intermediate merge. A [dispatch law](Proofs/CodecRoofChargedDispatchLaws.bend)
checks both switches and equality with the ordinary adaptive receipt in
the other branches. Supply `~Bound.exact_charged` to
`Dense.focus_with`, `Dense.encode_with`, and `Dense.decode_with` to use it
throughout a focused plan. Run `make verify-roof-charged-correction` for the
composed proof.
`make codec-roof-count` exercises the opt-in native fixtures. The built
`roof-merge` executable accepts `roof-charged` for a full-root run.
The [scheduler laws](Proofs/CodecRoofScheduleLaws.bend)
compose stage equality and preservation from the actual seed
through the final histogram. The public merge query with native
coefficient addition returns exactly the report from the same
scheduler using a full-table scan. This preserves the count or
cutoff, work and peak sizes. The [numeric deposit law](Proofs/CodecHistogramIndexLaws.bend)
checks the logical address as well as the native read after a
deposit or replacement. The
[weighted emission laws](Proofs/CodecRoofEmitMassLaws.bend) show
that a selected bucket gains exactly its reference coefficient at a
symbolic positive digit radix, including multiple sparse terms at the
same address. The [support laws](Proofs/CodecRoofEmitBoundsLaws.bend)
check the actual terminal allocation and derive admissible addresses
from the cap and an input geometric bound. The [term readout laws](Proofs/CodecRoofTermsLaws.bend)
recover the actual closed spectrum as the ordered hole and parity
pairs and check that the admitted read indices route to those same
bins. The prefix-derived schedule has at most ten stages, and
grouping preserves a hole bound on each original byte.
The [insertion effect](Proofs/CodecRoofInsertEffectLaws.bend) gives
the exact address, old value and replacement of every successful
probe. The [pointwise array laws](Proofs/CodecArrayAllLaws.bend)
use that read and write to pass predicates between arrays and their
leaves. The [layer support laws](Proofs/CodecRoofLayerSupportLaws.bend)
use them for the common hole bound on every occupied slot. The
bound starts at zero in the seed, survives actual coefficient
merges, and grows by at most seven at a column transfer. A shift
with a total bound of 70 admits every terminal address.
The [scan proof](Proofs/CodecRoofScanSupportLaws.bend) obtains the
bound for each native source read and delivers it to the destination
through the whole grouped scan. The
[prefix schedule law](Proofs/CodecRoofScheduleBytesLaws.bend) provides
a seven-hole bound for every byte in each actual mask-derived stage.
The finite check of the [native byte domain](Proofs/CodecRoofByteBoundLaws.bend)
is independent of the upper histogram proofs. The
[scheduler support law](Proofs/CodecRoofLayersSupportLaws.bend)
starts at the actual zero-hole seed and carries the support through
every returned source layer. It supplies a total bound of 70 for the
final stage and preserves the exact cutoff outcomes. A terminal
transfer theorem can consume these witnesses for each prefix.
The [spectrum laws](Proofs/CodecRoofWeightsLaws.bend) give merging
and emission one shared count model. The
[native insertion law](Proofs/CodecRoofInsertMassLaws.bend) proves
that a successful insertion increases each observed geometry key
and hole/parity label by exactly the incoming weight at that label,
assuming additive digit valuation. It uses the actual native probe
witness and the [array sum law](Proofs/CodecArrayMassLaws.bend).
The [intermediate advance law](Proofs/CodecRoofAdvanceMassLaws.bend)
adds the original byte's shifted and capped spectrum to the exact
projected key and fixes the totals of fresh and seeded layers. The
[shifted coefficient law](Proofs/CodecRoofShiftPreimageLaws.bend)
identifies the source of a destination label. The destination hole
count must cover the byte's charge and fit the cap. The source
label subtracts that charge and XORs the parity with the byte's
parity change. The equality holds for any digit valuation and
every sparse spectrum. The
[group expansion law](Proofs/CodecRoofGroupMassLaws.bend) composes
the running count through every admitted original byte and every
group of one occupied source slot. A blocked group contributes
zero, and an exhausted run produces no counted layer. The
[ungrouped reference law](Proofs/CodecRoofChoiceMassLaws.bend)
counts each original byte once with its representative's gate for any
additive observation.
The [source-span law](Proofs/CodecRoofSpanMassLaws.bend) composes
the same additions through every native read in an intermediate
scan. The [array order laws](Proofs/CodecArrayOrderLaws.bend) connect
a native in-range read on a perfect table to the corresponding element
of the table's list view. Its length equals the array capacity and its
weighted sum equals the whole-table sum. The
[ordered slot law](Proofs/CodecRoofSpanOrderLaws.bend) packages all native
reads in that order. The [span total law](Proofs/CodecRoofSpanTotalLaws.bend)
then checks that the weighted native span sum equals the full table's
sum when the table has the expected depth and every outside slot is open.
The [weighted spectrum laws](Proofs/CodecRoofWeightedLaws.bend)
let each hole and parity label carry any natural-number weight.
The actual capped shift is equivalent to one fold over the source bins
with the continuation score evaluated at the shifted hole count and
parity, and set to zero above the cap. Adding two continuation scores
adds their weighted counts. The sparse merge adds weighted sums under
additive digit valuation.
The [layer observation laws](Proofs/CodecRoofLayerObservationLaws.bend)
carry the same reasoning through the actual seed, offers and native hash
inserts. One observation proof covers each byte, group and source span.
The former per-label proofs specialize it to a single label.
The [weighted layer laws](Proofs/CodecRoofWeightedLayerLaws.bend)
instantiate the scan with arbitrary continuation counts by key, holes
and parity. The seed has the score of one empty word. The
[byte law](Proofs/CodecRoofLabelScoreLaws.bend) evaluates a successor
score on its original coefficients using the actual shift and cap.
The [combined source-score law](Proofs/CodecRoofStageScoreLaws.bend)
sums the admitted original bytes' scores at each source label. Using
that single score to observe the source spectrum gives exactly its
grouped contribution. The [whole-source law](Proofs/CodecRoofWholeSourceLaws.bend)
lifts the slot equation to an arbitrary native table. The
[completed-stage law](Proofs/CodecRoofCompletedStageLaws.bend) turns a
successful intermediate scan on a certified source into one backward
recurrence step. It uses the supplied additive digit valuation.
The [terminal indicator](Proofs/CodecRoofTerminalScoreLaws.bend) selects
the same admitted coefficient as the native histogram.
The [terminal histogram law](Proofs/CodecRoofTerminalMassLaws.bend)
carries both its numeric total and its physical depth through a
native update. The [terminal choice law](Proofs/CodecRoofTerminalChoiceMassLaws.bend)
adds the guarded original-byte contributions, and the
[terminal source-span law](Proofs/CodecRoofTerminalSpanMassLaws.bend)
extends that result to the actual final scan using the shared
weighted span observation. It uses the per-slot geometric support
and verifies the read address for any reserved hole/parity label.
The [completed terminal law](Proofs/CodecRoofCompletedTerminalLaws.bend)
checks that the selected histogram bin increases by the preceding
layer's continuation count under the same backward score recurrence.
The [sparse-spectrum lookup law](Proofs/CodecRoofTermSelectLaws.bend)
recovers the exact digit at each reserved histogram label even when
zero bins are omitted. The one-column scheduler uses this law to give
the exact preceding score in its returned spectrum. The
[backward score](Proofs/CodecRoofBackwardLaws.bend) applies the column
score to the continuation for each remaining suffix. The
[native scheduler law](Proofs/CodecRoofSchedulerScoreLaws.bend) carries
the table and hole-support certificates through each actual stage,
then evaluates that recursive score on the original seed. It applies
to completed spectra under the exact arithmetic premises for the
intermediate merge and terminal deposit. The
[factored arithmetic law](Proofs/CodecDigitsFactoredLaws.bend)
checks addition at the explicit 2^37 radix. The
[factored spectrum law](Proofs/CodecRoofWeightsFactoredLaws.bend)
threads those factors through the full sparse merge and checks every
hole/parity coefficient at that radix.

The weighted continuation fold equals the direct recursion for every
schedule whenever the selectors agree on each byte. Bend also checks
that agreement for the actual representative selector.
[Backward agreement laws](Proofs/CodecRoofBackwardAgreementLaws.bend),
[selector equality](Proofs/CodecRoofForwardSelectorLaws.bend).

Each final cursor of the production forward schedule uses at most
70 holes, independently of the configured cap. Every accepted cursor
has an in-range address, and its masked read selects exactly one
hole/parity label. Consequently, for every prefix and every reserved
label, the actual reference histogram at its allocated depth gives
the direct representative backward count.
[Forward bounds](Proofs/CodecRoofForwardBoundsLaws.bend),
[exact label routing](Proofs/CodecRoofLabelReadLaws.bend),
[prefix histogram law](Proofs/CodecRoofReferenceLabelLaws.bend).

The scheduler now uses the direct continuation count with the
actual native representative callback. The per-column proof equates
its score with the weighted source fold. Specializing the scheduler
to the production merge key and frontier plan gives this count at
every reserved label of a completed spectrum under the arithmetic
premises. The reference histogram reads the same count when supplied
with the separately checked selector equality.
[Direct stage laws](Proofs/CodecRoofDirectStepLaws.bend),
[native spectrum law](Proofs/CodecRoofNativeKeyLaws.bend),
[reference count transport](Proofs/CodecRoofNativeReferenceLaws.bend).

The lower lookup preserves the coefficient cache and sums the cells
that satisfy the upper label's hole and residue constraints. The
production fold then computes a dot product of the upper counts and
those lower weights under its exact arithmetic premises. Matching
values at each paired upper histogram label give equal lower totals,
including when the readout omits zero coefficients.
[Lower weight and sum laws](Proofs/CodecRoofBandSumLaws.bend),
[paired spectrum aggregation](Proofs/CodecRoofBandPairsLaws.bend).

The reference histogram readout visits exactly the reserved even and odd
slots for each hole count. It emits positive bins in reverse slot order
and calls the supplied digit conversion with each original natural count.
An exact snapshot connects this paired readout to the affine array.
[Reference readout laws](Proofs/CodecRoofReferenceTermsLaws.bend).

The reference reader and the native lower fold give a dot product
of the original natural upper counts and the eligible lower weights
when the conversion preserves count values and the fold arithmetic is
exact. If the native sparse lookups agree with those reference counts at
each reserved label, the two histogram readouts give the same valued
native result. Each completed scheduler run has the paired terminal
shape required to apply these laws, and a cutoff has no count.
[Reference weighted total](Proofs/CodecRoofReferenceSumLaws.bend),
[native-reference agreement](Proofs/CodecRoofReferenceMergeLaws.bend),
[scheduler spectrum shape](Proofs/CodecRoofSpectrumShapeLaws.bend).

The production prefix comparison uses the actual raw and merged scans
and their common direct continuation count at each reserved label. It
transfers the equality to the merge receipt after a completed scan.
A cutoff produces a deferred receipt with its recorded work and peak
sizes. Matching the two per-label proof bodies to the input callbacks
checks in separate entries. Loading both bodies into the same entry
exceeds the pinned CPU cap.
[Prefix and receipt agreement](Proofs/CodecRoofPrefixBandLaws.bend).

The factored multiplier now stops splitting when the remaining
quotient is zero. Its value law checks at the codec's fixed 2^37
radix as well as at symbolic positive factors.
[Exact band product laws](Proofs/CodecRoofBandCountLaws.bend).

The native roof fold and reference readout now call the explicit
factored guarded addition, multiply-and-add, and scalar lift. Each
operation has checked value laws at symbolic factors and the fixed
production radix. The aggregate receipt still takes arithmetic premises.
Combining the fixed operation proofs in that entry forces the pinned
checker to expand the large radix during type conversion.
[Band arithmetic laws](Proofs/CodecRoofBandCountLaws.bend),
[scalar lift laws](Proofs/CodecDigitsFactoredLaws.bend).

The lower coefficient scatter and row-layer laws now check the
actual native table updates under the add and scale equations. Each
row layer adds a convolution over its scanned source coefficients.
With in-range labels, the destinations are ordinary cell totals.
Zero-valued source coefficients contribute zero and need no write
bound. A bound on the source support plus one row width suffices for
the actual row factor.
[Weighted scatter](Proofs/CodecRoofLowerScatterLaws.bend),
[native row layer](Proofs/CodecRoofLowerLayerLaws.bend),
[logical cell indices and support](Proofs/CodecRoofLowerAddressLaws.bend).

The native seed has one at cell total zero and zero in the other
logical slots. Each fresh row computes its convolution and has zero
mass at or above the prior support bound plus the row width. The
seeded sweep maintains the support and table depth through all rows.
The 12-by-10 production lower band supplies the capacity bounds
directly, with 121 logical slots.
[Lower support and seed](Proofs/CodecRoofLowerSupportLaws.bend),
[seeded sweep](Proofs/CodecRoofLowerSweepLaws.bend).

Each logical coefficient read from the native sweep equals the
corresponding coefficient of a natural-number polynomial whose row
factors have exact binomial weights.
[Row populations](Proofs/CodecRoofPopulationLaws.bend),
[native coefficient equality](Proofs/CodecRoofLowerPolynomialLaws.bend).
Given the digit arithmetic and address bounds, the native weighted sum
over supplied upper labels uses those polynomial coefficients. The actual
cache builder returns the cache used by the weighted proof when its
validation succeeds. A closed merge receipt has the polynomial dot
product as its value, and a cutoff produces a deferred receipt with its
work and peak counters. The 12-by-10 specialization supplies the address
bounds directly.
[Polynomial weights and merge receipts](Proofs/CodecRoofWeightedPolynomialLaws.bend).
A physical row reference counts words that obey the occupied and
vacant positions in the prefix masks. For consistent masks, grouping
those words by their occupied-cell counts produces the same row factor
as the binomial generator. The product of these physical factors
agrees with the lower polynomial at every coefficient. The native
merge law then uses that product for any supplied upper spectrum under
its arithmetic and address premises.
[Physical row language and product](Proofs/CodecRoofPhysicalRowLaws.bend).
The reference assembly builds lists of complete lower layouts by
appending actual row words and bucketing their Cartesian combinations
by occupied-cell total. Each accepted word appears exactly once in
its row table expansion. Each assembly bucket's length equals the
polynomial coefficient, and the native weighted receipt agrees with
those lengths under the existing premises.
[Explicit lower assemblies](Proofs/CodecRoofAssembliesLaws.bend).
A single assembly step now preserves exact occurrences. If the
predecessor and its row each occur once in their respective buckets,
the extension occurs once at their combined population and nowhere
else in the next table. If either component is absent, the extension
is absent. The independent row-bit inspection returns either failure
or the only admissible free-cell population, within the enumerator's
range.
[Assembly multiplicity](Proofs/CodecRoofAssemblyMembersLaws.bend).
The row inspection now supplies the occurrence proof for the complete
actual group list. An eligible row has one occurrence and a rejected
row has zero. The empty layout occurs once in the zero bucket of the
seed, which supplies the predecessor for the first exact step.
[Physical choices and seed](Proofs/CodecRoofAssemblyChoicesLaws.bend).
The seeded sweep carries the occurrence proof through every row.
For any sequence of width-correct positioned row words, direct
inspection predicts one copy at their accumulated population if the
rows pass and the total is in range. All other buckets have zero
copies of that layout. This also covers any intermediate population
outside the configured coefficient table.
[Full-sweep layout occurrences](Proofs/CodecRoofAssemblySweepLaws.bend).
Physical transposition is a bijection on rectangular word grids.
It preserves the bit at each swapped coordinate. Native U32 columns
read and reconstruct the same lower cells, and the top-first sweep
recipe is bijective with its rectangular grid. The native recipe
bridges the bottom-origin masks to the top-first sweep order and uses
the same exact occurrence law.
[Grid transposition](Proofs/CodecRoofGridLaws.bend),
[native sweep rows](Proofs/CodecRoofNativeRowsLaws.bend).
Under matching native widths, the lower sweep inspects exactly the
column masks and physical occupied cells. Its layout occurs once at
the total given by this native predicate and nowhere else in range.
The lower mask check taken row by row equals the mask check taken
column by column. For any prefix, the native observations split
exactly into this lower mask gate and the shifted upper gate.
[Native lower eligibility and the prefix split](Proofs/CodecRoofNativeEligibilityLaws.bend).
Masks compiled from a prefix are disjoint in every column. They pass
the native lower-cache conflict check and supply consistent physical
rows to the assembly proof. For valid scheduler limits, the actual
10×20 merge uses that prepared 12×10 table. Under the digit arithmetic
premises, it reports the joint-budget assembly count for its emitted
spectrum or defers with the scheduler counters.
[Prefix masks and merge receipt](Proofs/CodecRoofPrefixConsistencyLaws.bend).
Splitting a full column grid into physical lower rows and upper
columns is a bijection, including when one band is empty. At the
12-row cut the upper words are exactly the native columns shifted
down by 12. The lower sweep reads the same cells from the other
end of the row order. The two band mask checks together equal the
full prefix predicate.
[Band bijection](Proofs/CodecRoofBandsLaws.bend),
[prefix and sweep coordinates](Proofs/CodecRoofBandPrefixLaws.bend).
The two band populations add to the catalog population. If all
columns reach the cut, the catalog hole count is the lower band's
vacancies plus the upper column holes.
[Band population and hole totals](Proofs/CodecRoofBandStatsLaws.bend).
The catalog's intersection and union masks are the reductions of
the physical rows. With an occupied highest row, the catalog's
contiguous-occupancy rule requires every row to be nonempty. On a
joined 10×20 grid the structural test is therefore the lower row
population test, the upper zero-common and full-occupancy mask test,
and the catalog budget. For an upper byte word representing an
eight-row grid, the actual terminal cursor uses that same row gate
and retains its placement and hole-cap tests.
[Catalog rows and band gates](Proofs/CodecRoofBandRowsLaws.bend),
[upper terminal rows](Proofs/CodecRoofTerminalRowsLaws.bend).
The segmented scan and the full lower-population sum agree when
filtered by the combined hole and occupied-cell budget. At width ten
the upper parity label yields the same gate as using the full
occupied-cell total, and subtracting the joint population from the
two hull areas gives exactly the joint hole charge. The completed
native receipt has the full weighted assembly count for the
supplied upper spectrum under the existing premises.
[Joint budget and receipt](Proofs/CodecRoofJointBudgetLaws.bend).
The raw prefix histogram now counts the length of an explicit list of
accepted upper column assignments for each observed address. The native
options contain each compatible byte in 16 through 255 once. Their stored
populations and hole charges equal the physical values, and the cursor
label folds those charges and the physical parity for an accurate word.
[Explicit upper words](Proofs/CodecRoofUpperWordsLaws.bend),
[native options and labels](Proofs/CodecRoofUpperOptionsLaws.bend).
The explicit list stores physical bytes in stage order. The occurrence
law shows that any complete native upper layout appears once precisely
when replay of its one physical path accepts at the observed address.
The word comparison preserves exact column equality, and the native
option counts prove that the replay cannot hide a second matching
choice at any stage.
[Upper layout occurrences](Proofs/CodecRoofUpperMembershipLaws.bend).
The replay also exposes its terminal cursor. The hole count and parity
there equal the values computed directly from the layout's native bytes.
At a reserved address the layout occurs exactly once when the path
reaches an eligible terminal board and these physical values match the
bin. The proof covers holes up to both 70 and the requested cap.
[Replay metrics](Proofs/CodecRoofUpperTraceLaws.bend),
[physical bin occurrences](Proofs/CodecRoofUpperPhysicalBinLaws.bend).
The trace factors into selecting one byte per stage and checking its
geometry. A selected word reads back to the requested layout. Its
geometry run agrees with the executable rolling placement scan,
including all three padded right-wall windows. Its ceiling-run state
agrees with the direct physical row. With the compiled catalog, this
gives the canonical roof exclusion on a board with the same
upper-band columns.
[Byte selection](Proofs/CodecRoofTraceChoiceLaws.bend),
[rolling windows](Proofs/CodecRoofTraceRollLaws.bend),
[canonical roof exclusion](Proofs/CodecRoofTraceRoofLaws.bend).
For every prefix, the actual compiled schedule selects every
ten-column layout whose byte codes lie in 16 through 255 and meet
the upper masks. The witness records the selected word, its
equality to the schedule result, and the original column codes
in order. The selection proof uses the exact native option counts
and the same mask test as the full board's prefix split.
[Upper word availability](Proofs/CodecRoofTraceAvailableLaws.bend).
For a playable board with every column at height 17 or higher,
the concrete projection that zeros the lower twelve rows
preserves roof exclusion. The proof constructs the required
per-column height and upper-word witnesses directly from the
original board.
[Full-board projection](Proofs/CodecRoofTopLaws.bend).
The playable-height and tall-column evidence now supplies the
native byte range directly. The exact selected codes reconstruct
the same ten physical lanes as the upper-board projection.
Together, these proofs establish that the compiled trace under
compatible upper prefix masks returns the canonical exclusion
of the original full board.
[Native byte range](Proofs/CodecRoofTraceRangeLaws.bend),
[full-board trace](Proofs/CodecRoofFullTraceLaws.bend).
A reserved bin contains a physical layout once exactly when its
row coverage, hole cap, physical hole/parity label and geometry
pass. For an upper word taken from a compatible playable tall
board, the same occurrence test uses the original board's
canonical roof predicate. The raw upper row gate agrees with
both the catalog summary and the row-by-row eight-row grid test.
[Physical bin gates](Proofs/CodecRoofBinGateLaws.bend),
[full-board bin occurrences](Proofs/CodecRoofFullBinLaws.bend),
[catalog row eligibility](Proofs/CodecRoofBinRowsLaws.bend).
The packed spectrum uses the same continuation count as the raw
histogram at each reserved label. Given the two checked count
contracts, its bin is the length of the explicit upper layout list.
Weighting those lengths by the physical lower assembly counts gives
the same joint-budget total as the sparse packed bins, including
labels that become zero and disappear from the spectrum. The generic
receipt law transfers that total to a completed result and preserves
the scheduler counters on cutoff.
[Packed layout weights and receipt](Proofs/CodecRoofLayoutWeightLaws.bend).
The weighted prefix sum now equals the length of an explicit list
of upper and lower completion pairs. Each reserved upper bin is
paired with exactly the lower buckets that pass the joint budget.
An inspected lower layout has one copy at its eligible population
and zero if rejected. For any reserved label, the pair multiplicity
is its upper multiplicity times this lower test. The native receipt
transfers to the pair count under the weighted-bin and arithmetic
contracts, preserving deferral.
[Explicit prefix pairs and receipts](Proofs/CodecRoofBoardPairsLaws.bend).
The complete pair-list occurrence is a single indicator. A pair
can contribute only at its upper word's physical hole/parity label.
At that label its upper trace and rows, the address bounds, and its
inspected lower layout's joint budget determine whether it occurs.
The board projection uses the same native lower recipe and
transports this indicator along the separately checked canonical
geometry equality. It applies at the production twelve-row,
ten-column lower band. The remaining proof must identify the
reference pair list with the structural full-board population
through the band bijection and relate it to every adaptive query.
[Reserved label fold](Proofs/CodecRoofPairLabelsLaws.bend),
[complete pair membership](Proofs/CodecRoofPairMembershipLaws.bend),
[native board projection](Proofs/CodecRoofFullPairsLaws.bend).

Every materialized upper/lower pair in the ten-column prefix list
reconstructs a rectangular board. The lower bucket proof recovers
each ordered row at the width of its prefix mask. The upper proof
recovers exactly ten eight-cell columns, including the native word
values. The whole-board laws use the band split and join to prove
both round trips on this domain. These laws cover the twelve-row
lower band used by the 10×20 codec. The native lower sweep emits rows
in increasing physical row order. Its raw pair agrees with the typed
board projection, even when the inspector rejects the board. The weighted sum counts an explicit
board list, with exact zero-or-one occurrence for every board in the
reference query's physical carrier. Under the weighted-bin and native
budget contracts, the exact native receipt contains the same count.
[Lower bucket carriers](Proofs/CodecRoofLowerCarrierLaws.bend),
[upper layout carriers](Proofs/CodecRoofUpperCarrierLaws.bend),
[whole-board reconstruction](Proofs/CodecRoofPairCarrierLaws.bend),
[native pair projection](Proofs/CodecRoofProjectedPairLaws.bend),
[physical board population](Proofs/CodecRoofGridPopulationLaws.bend).

The lower inspection returns the canonical occupied-cell total iff
the lower prefix and all lower rows pass. Its slot capacity covers
every possible occupied total. When the upper masks fit, the same
test uses the full canonical prefix. The upper trace's hole and
occupied-cell totals agree with the catalog's totals on those
columns. On a board whose columns reach the split, the joined
upper label and lower population enforce the exact catalog hole
cap and parity.
[Lower band and full-prefix tests](Proofs/CodecRoofPhysicalLowerLaws.bend),
[upper catalog totals](Proofs/CodecRoofUpperCatalogLaws.bend),
[whole-board budget](Proofs/CodecRoofCatalogBudgetLaws.bend).

A successful upper trace requires every upper column to lie in
the byte range 16 through 255 and to satisfy the upper prefix
masks. On a playable board this byte range is equivalent to every
column reaching at least height seventeen. The guarded trace
applies the canonical roof exclusion on that domain and returns
false outside it. A physical codec grid produces a playable game
board with the exact same columns, and canonical exclusion implies
the occupied ceiling needed by the catalog row law.
[Trace admission](Proofs/CodecRoofTraceAdmissionLaws.bend),
[guarded geometry](Proofs/CodecRoofTraceGuardedLaws.bend),
[playable board projection](Proofs/CodecRoofPlayableGridLaws.bend),
[occupied ceiling](Proofs/CodecRoofOccupiedCeilingLaws.bend).

For every physical 10×20 grid and prefix, the explicit excluded-board
population contains the grid exactly once if every column reaches height
seventeen, the board matches the prefix, the canonical roof exclusion
passes, and the board passes the structural catalog at the requested
hole cap. It contains the grid zero times otherwise. The geometry and
combined band budget imply the upper-hole bounds used by the native
label. The split row gates and combined budget give the same structural
decision as the catalog when the ceiling is occupied.
Run `make verify-roof-canonical` from `proofs-bend/` to check the
complete occurrence proof with the extended CPU allowance.
[Upper-label bounds](Proofs/CodecRoofAcceptedLabelLaws.bend),
[catalog row and budget tests](Proofs/CodecRoofCatalogStructureLaws.bend),
[canonical grid occurrences](Proofs/CodecRoofCanonicalPopulationLaws.bend).

For valid fixed merge limits, each completed native upper bin and the
raw reference histogram agree at the same reserved hole/parity label
under the digit addition equations. Combining that result with the
lower assembly receipt gives the length of the physical board
population for the requested prefix. A scheduler cutoff stays deferred
and keeps the same transition and peak counters. The composed target
`make verify-roof-receipt` checks both the generic connection and its
specialization to the production radix. That specialization discharges
the guarded deposit, fused product, zero, and one equations. The native
addition, merge addition, and row-weight scaling wrappers still require
their exact value equations. The adaptive counter's middle branch uses
this same fixed-limit report at depth ten with two bins per slot.
It invokes row correction when that report is deferred. The
[public dispatch laws](Proofs/CodecRoofMissingOptionsLaws.bend) preserve
a completed intermediate result and select the direct count on a legal
small product.
[Prefix bin counts](Proofs/CodecRoofPrefixBinsLaws.bend),
[fixed-limit physical receipt](Proofs/CodecRoofPrefixPopulationLaws.bend),
[adaptive middle branch](Proofs/CodecRoofAdaptiveMiddleLaws.bend).

The direct branch carries its radix through the natural histogram
readout. The production callers supply the codec's fixed radix.
Each reserved natural bin counts the physical upper layouts at that
label. Its digit lift and the lower-band fold give an exact physical
board count in the same population used by the merge. The direct
receipt at the production radix needs the remaining scatter addition
and row-weight scaling equations. Check it with `make verify-roof-direct`.
The empty-option shortcut returns exact zero for every supported prefix
with an unavailable column. The stage construction retains every column
test, so every upper label has an empty layout list and the whole
physical population is empty. This branch needs no arithmetic premises
or search fuel. The public entry point uses the checked dispatcher,
including the actual option test and work thresholds for the direct
and merge paths. The dispatch carries the two radix factors and
multiplies them on the direct path.
[Empty option shortcut](Proofs/CodecRoofMissingOptionsLaws.bend),
[Direct histogram](Proofs/CodecRoofDirectTermsLaws.bend),
[direct receipt](Proofs/CodecRoofDirectPopulationLaws.bend).

One row correction checks its whole, empty-row and full-row child
results in that order. It returns the first deferred or unsupported
receipt. When all three children carry sound canonical counts,
subtracting the two disjoint uniform classes gives the exact mixed-row
count with canonical digits. The native seven-row traversal now
applies this rule recursively, keeping the previous forced masks in
all three children and passing forced-row depth to the actual relaxed
leaf callback. A conflict between a forced row and the prefix masks
makes every descendant return exact zero. The recursion therefore
needs no separate count premise for a skipped child.

The relaxed reference population enumerates upper words allowed by
the original prefix and roof geometry. Each word carries the number
of physical lower layouts satisfying the shared hole and parity
budget. Appending a forced row intersects the existing column masks
with that row’s physical cells. Bend checks that each weighted word
contributes to exactly one of the mixed, empty or full row classes.
The full-height correction theorem uses this partition directly.
Its leaf premise is scoped to the prefix, hole cap and fuel of the
same query. The actual forced-row option compiler has a checked
enumeration law. Filtering the options before the geometry walk
produces exactly the physical layouts that pass the final mask,
in the same order and with the same lower-board weights. Their
sum is the zero-mixed-row model count. The relaxed backward
recurrence counts the physical upper words of each hole and parity
bin. The proof reuses the compiler’s interior and right-wall
representative checks and transports the original word’s hole and
parity labels. Under the digit-addition premises, a completed
native spectrum carries those exact physical multiplicities.
The weighted-bin theorem proves that summing all reserved hole and
parity bins against their lower-layout coefficients gives exactly
the weighted physical count. It applies to the actual forced-row
column compiler and accounts for branches pruned above the cap.
The native paired readout visits labels in increasing order and
places odd before even. That order gives the same dot product.
The shared sparse readout proof handles omitted zero entries and
identifies the emitted terms with that sum. The relaxed join receipt
uses the actual native lower cache and preserves both transition and
peak counters when completed or deferred. The production masked scan
inherits this receipt when every column has options, using its
standard cache builder and compiled geometry. These laws assume the
digit addition, scaling, deposit, and accumulation equations for the
chosen valuation. When any column has no options, the masked
reference has no layouts and the native scan returns exact zero.
The scan value law covers both branches and identifies each exact
receipt with the population of the compiled masked schedule. It
uses the chosen valuation's digit equations. The prepared-mask
value law identifies the same masked population with the
row-correction model at zero mixed rows for a full-height row
query and its supplied plan. The single-plan form rewrites the
prepared query using the same interior checks and border as the
masked scan. The band join preserves normalization
when the lower coefficients and upper counts are normalized. The
actual lower cache has that invariant if native addition preserves
normalization. The lower-row factors, the scale, and the seed are
checked. The upper proofs carry normalized digits through bin shifts,
bin merges, terminal deposits, and the final histogram readout under
the appropriate addition closure premises. The complete upper scheduler
and the actual cache join now supply the checked normalization invariant
for each masked measure.

The relaxed leaf count can exceed structural prefix capacity because it
includes layouts that row correction will remove. Its exact digit bound
needs a raw population ceiling. The reference enumeration adds at most
the product of its stage option counts times a uniform terminal weight
bound. A lower row contributes at most two raised to its free-cell
count. Each coefficient sums at most 121 source slots, and the
terminal weight sums at most 121 coefficients. On the full-height
key, this gives a raw ceiling of `240^10 × 121^13 × 2^120`.
The checked symbolic bound uses seven bits for 121 slots and eight
for 240 upper bytes. The native prefix masks fix the resulting
exponent at 291, and the prefix validity law supplies the consistency
premise for the twelve lower rows. A native wide-digit fixture found
that the computed ceiling fits eight 37-bit limbs. The checked
public limit uses at least 27 bits per limb from the configured
radix factors. Eleven limbs suffice for the binary ceiling, and
an exact normalized number below that ceiling supplies the
canonical weight expected by row correction. The specialization to
every native prefix supplies lower-row consistency and the binary ceiling
of `2^291`. The prepared receipt theorem identifies the assembled
population and converts a normalized exact receipt for that count into
the row-correction contract. The composed scan theorem supplies exactness
from the actual report at either option-guard branch, under the digit
arithmetic and final normalization premises. Deferred and unsupported
outcomes remain inconclusive. The fixed correction core now uses
these receipts at every forced-row child. Its depth schedule stays
within the scan proof's range, and the native scale, deposit and
accumulation equations are supplied by checked proofs. The resulting
count is the canonical seven-mixed-row population under the value and
normalization-preservation laws for the two native adders. The correction
uses the masked measure normalization proof at each configured depth.
The [native digit arithmetic laws](Proofs/CodecRoofBandDigitsLaws.bend)
now establish both value and normalization preservation for each adder.
The [native lower cache law](Proofs/CodecRoofLowerDigitsLaws.bend)
uses the checked native adder and bounded scaling to prove normalization
for every returned lower coefficient cache at the full-height prefix key.
The sweep carries a symbolic radix index and an equality to the physical
radix when applying the arithmetic proofs.
The [native masked-measure law](Proofs/CodecRoofHistogramDigitsLaws.bend)
proves normalization of every exact native masked-count receipt. The grouped
scan and scheduler proofs advance the proof index by seven for hole support
and keep it fixed for digit normalization. The radix equality identifies
that index with the configured adder's radix. The checked induction covers
sparse-bin insertion, the terminal histogram, and all cutoffs.
The [fixed correction law](Proofs/CodecRoofRelaxedLeafLaws.bend) now
composes those normalization proofs with checked native value equations
and the checked row partition. Every exact result from the full-height
seven-row correction carries the canonical count of its weighted mixed-row
model. Run `make verify-roof-relaxed-leaf` for the composed law.
The [public dispatch laws](Proofs/CodecRoofMissingOptionsLaws.bend) identify
both calls to the fixed correction, for large upper option products and for
an intermediate merge that returns Deferred. The [public correction law](Proofs/CodecRoofRelaxedLeafLaws.bend)
uses those receipt equalities to give the canonical weighted count at
the public entry point on either route. The [corrected terminal laws](Proofs/CodecRoofCorrectionRowsLaws.bend)
identify the canonical mixed-row check on a packed grid. Separated ceiling
runs supply the eighth mixed row, and each over-cap word contributes zero
lower layouts. The resulting terminal weight is identical in the corrected
model and the canonical enumeration for every completed packed word.
The [schedule law](Proofs/CodecRoofCorrectionCountLaws.bend) carries this
equality through each child and sibling in the compiled mask schedule.
It rebuilds the exact packed grid at a leaf using the checked byte bound.
The corrected population therefore equals the unbinned sum of canonical
terminal weights for any lower coefficient model. The [correction root law](Proofs/CodecRoofCorrectionRootLaws.bend)
applies the equality to the actual full-height prefix query with its
compiled plan and assembled lower coefficients. Run
`make verify-roof-correction-root` to check that composition. The
[histogram law](Proofs/CodecRoofCanonicalWeightLaws.bend) groups the same
sum by the reserved hole and parity labels across the schedule. The
[layout readout law](Proofs/CodecRoofCanonicalReadoutLaws.bend) then
identifies those counts with the explicit upper layouts for any
compiled prefix. The [physical population composition](Proofs/CodecRoofCorrectionPopulationLaws.bend)
then proves that the correction model counts exactly those reconstructed
boards for every full-height prefix, hole cap and fuel parameter. Run
`make verify-roof-correction-population` for the composed check. The
pointwise [occurrence law](Proofs/CodecRoofCanonicalPopulationLaws.bend)
identifies the same words with the actual ceiling exclusion and catalog
admission. The [word carrier laws](Proofs/CodecRoofWordLaws.bend) give a
bijection to the catalog's top-first words and preserve the structural
statistics. The [word prefix law](Proofs/CodecRoofWordPrefixLaws.bend)
identifies typed prefix comparisons with the actual column observations.
The [word population and interval laws](Proofs/CodecRoofWordIntervalLaws.bend)
relate exact word occurrences to the ordinary reference subtree count.
If every word already matches the fixed prefix, restricting and removing
its fixed bits preserves the original cardinality. The
[structural capacity laws](Proofs/CodecRoofStructuralCapacityLaws.bend)
specialize the occurrence result to the actual physical roof population.
The reference tree with an explicit prefix predicate splits its structural
capacity into the excluded physical count and the retained count.
The heavy check is `make verify-roof-structural-capacity`. The
[word scope laws](Proofs/CodecRoofWordScopeLaws.bend) show that each word in
the physical population shares the requested prefix. The
[subtree laws](Proofs/CodecRoofSubtreeLaws.bend) remove the explicit prefix
predicate within that interval and give the exact split of the ordinary
reference count. The ordinary tree carries only the hole cap in its
context, so zero and one children belong to the same counted tree.
The checked physical child partition equates their sum to the
parent's physical exclusion count. The [route laws](Proofs/CodecRoofWordRouteLaws.bend) show
that this table is the subtree selected by those bits from the full
reference tree and that the native cursor and nonempty count query see
the same prefix. Appending a single prefix bit extends that exact route
by the corresponding branch, the same split used by deferred retries. A branch with zero structural weight has zero
exclusions by the partition, so its synthesized zero receipt satisfies
the same contract as a native receipt. Run `make verify-roof-subtree`
for the composed count. The native structural weights, full adaptive
receipt proof and complete native rank/select invariant remain open.
[Recursive correction](Proofs/CodecRoofRecursiveCorrectionLaws.bend),
[prefix conflicts](Proofs/CodecRoofCorrectionGuardsLaws.bend),
[weighted row partition](Proofs/CodecRoofRowPartitionLaws.bend),
[relaxed population](Proofs/CodecRoofRelaxedPopulationLaws.bend),
[mask and weighted count](Proofs/CodecRoofRelaxedMasksLaws.bend),
[prepared row-correction value](Proofs/CodecRoofPreparedMasksLaws.bend),
[native masked bins](Proofs/CodecRoofSchedulerScoreLaws.bend),
[physical bin multiplicities](Proofs/CodecRoofRelaxedBinsLaws.bend),
[weighted physical total](Proofs/CodecRoofRelaxedWeightLaws.bend),
[sparse readout](Proofs/CodecRoofSparseWeightLaws.bend),
[native masked join and guarded scan](Proofs/CodecRoofRelaxedReceiptLaws.bend),
[empty masked column options](Proofs/CodecRoofRelaxedEmptyLaws.bend),
[masked scan value](Proofs/CodecRoofRelaxedLeafLaws.bend),
[canonical band arithmetic](Proofs/CodecRoofBandDigitsLaws.bend),
[lower-row weight bound and native scaling](Proofs/CodecRoofFactorBoundsLaws.bend),
[normalized lower coefficient cache](Proofs/CodecRoofLowerDigitsLaws.bend),
[upper bin normalization](Proofs/CodecRoofBinDigitsLaws.bend),
[native seed, emission and readout normalization](Proofs/CodecRoofHistogramDigitsLaws.bend),
[physical lower-band weight ceiling](Proofs/CodecRoofLowerCeilingLaws.bend),
[relaxed leaf mass bound and binary ceiling](Proofs/CodecRoofRelaxedCeilingLaws.bend),
[power bound and native digit budget](Proofs/CodecDigitPowerLaws.bend),
[join normalization and limb limit](Proofs/CodecRoofBandFoldDigitsLaws.bend). The
[canonical physical receipt](Proofs/CodecRoofPhysicalCorrectionLaws.bend)
then proves that every exact result of configured charged correction at a
fitting prefix has the canonical digits of that physical cardinality.
See `make verify-roof-physical-correction`.

The [fused shift laws](Proofs/CodecRoofFusedShiftLaws.bend) verify the
charged emitter for both intermediate layers and terminal histograms.
A single pass shifts, caps and scales the coefficients. Bins above the
cap are discarded before scaling. A unit charge uses the ordinary
emission. The proof compares the full metered result with the explicit
scale-then-shift path, so every fuel and capacity outcome and every
stored coefficient agrees.

The [layer update laws](Proofs/CodecRoofLayerSupportLaws.bend) share one
proof of probing and writing a slot for both hole support and normalized
digits. The seed is normalized at every radix of at least two. Given the
native addition closure laws, one actual scheduler emission preserves
normalization for both an intermediate layer and a terminal histogram.
The [grouped scan laws](Proofs/CodecRoofScanSupportLaws.bend) extend that
invariant across the complete scan of one source layer. The same proof
also carries the existing hole bound through that scan.
The [schedule induction](Proofs/CodecRoofLayersSupportLaws.bend) lifts
the invariant through every intermediate scan. For the actual forced-row
options, the [spectrum law](Proofs/CodecRoofHistogramDigitsLaws.bend)
checks the seed, the initially zero terminal histogram, and the
coefficients read out for a completed weighted join. The two native
addition closure laws remain premises of this spectrum law.
The [cache join law](Proofs/CodecRoofBandFoldDigitsLaws.bend) accepts the
actual cache record. Its array snapshot carries the indexed digit
invariant into the segmented fold, and the explicit cache equality
transfers normalization to the report returned by the native join.
The [masked measure law](Proofs/CodecRoofHistogramDigitsLaws.bend) uses
the configured radix and combines that join proof with the production
lower-cache builder and masked spectrum. It also checks the exact zero
returned by the empty-option guard. Its only arithmetic premises are
the two native addition closure laws.

[CodecRoofDense](Tetris/CodecRoofDense.bend) provides an opt-in ID
format for the full-height 10×20 keys. `compile` starts at the empty
prefix. `focus` takes a prefix in column-major, top-first order and
returns a suffix codec with its own zero-based ID interval. Its
remaining-bit argument and prefix length must sum to 200. An ID is
meaningful only within its key and prefix. Structural codecs and
earlier filtered formats retain their own ID assignments.

The dense walk keeps structural and excluded counts for the current
prefix. Each fork queries the zero-child exclusion count, derives the
one-child count by subtraction, and uses the retained zero-child mass
as the split point. A subtree with zero excluded layouts uses the
structural rank or select routine directly. `Missing` denotes a
rejected board or ID, `Deferred` signals an exhausted count, and
`Unsupported` covers an incompatible key, prefix, or count
partition. The allowance applies to each counter invocation. An
individual row-correction query can run multiple masked passes.
The [interval laws](Proofs/CodecRoofDenseLaws.bend) check the exact
canonical arithmetic and the branch guards when supplied exact
canonical partition counts. The [selection laws](Proofs/CodecRoofDenseSelectLaws.bend)
use those counts to build fork evidence and verify the complete
native selection walk, including its capacity guard for canonical
IDs. The [rank laws](Proofs/CodecRoofDenseRankLaws.bend) verify returned
numeric IDs and rejection against the same retained reference.
The [digit budget and inverse laws](Proofs/CodecRoofDenseBudgetLaws.bend)
show that any native encoder result fits the public digit guard
when the prefix readiness and capacity premises hold. Under those
premises, a successful encode decodes back to its board and a
successful decode re-encodes to its original canonical ID. Universal
native prefix correspondence and readiness for the actual complete
plan remain open.
Run `make codec-roof-dense` for the native nine-column checks,
or `make codec-roof-dense-exhaustive` to compare all 16,384
completions of the mixed 14-bit suffix with direct board
classification. The `roof`, `structural`, `roof-eight`, and
`structural-eight` runner modes reproduce the timing comparisons.

[CodecRoofLeading](Tetris/CodecRoofLeading.bend) opens the same
full-board format with only its first interval prepared. The first
four zero bits represent a first column shorter than 17 and
preclude the tall roof pattern. `open` prepares its structural
count and returns the interval through `leading_capacity`.
`encode` and `decode` can use that interval immediately, even at
zero roof fuel. For ID zero, the leading decoder first tries the
all-zero suffix and uses it if the ordinary encoder assigns rank
zero. Outside the interval, the operations use the full dense codec
and preserve the original IDs. `warm` prepares and retains that full plan
for repeated queries, and `capacity` requests the full retained
count. Those operations can defer when their counter fuel runs
out. The [leading interval laws](Proofs/CodecRoofLeadingLaws.bend)
check the zero exclusion count, the optimized plan, and the
rank and selection correspondence under the existing suffix
readiness conditions. Run `make codec-roof-leading` for the native
endpoint and fallback check.

For repeated queries that share a known prefix, use
[CodecRoofSlice](Tetris/CodecRoofSlice.bend).
`prepare(steps, remaining, prefix, plan)` resolves the prefix once
inside the enclosing dense plan. The slice stores the resulting suffix
plan and the first ID in the enclosing ID space. `encode` takes a
suffix word and returns its enclosing ID. `decode` takes an enclosing
ID and returns the suffix. Prepend the prefix with `CodecPrefix.join`
to recover the entire word. IDs below the slice or at or above its end
return `Missing`. Prefix preparation can defer at an unfinished count.
The [slice laws](Proofs/CodecRoofSliceLaws.bend) check preparation from
exact split evidence, then connect encoding and decoding to the same
counted reference without renumbering. Decode exactness uses canonical
ID and offset digits. Run `make codec-roof-slice` for the seven- and
eight-column starting fixtures, absolute ID comparison, and boundary
and digit guards.

[CodecRoofRank](Tetris/CodecRoofRank.bend) encodes in the same dense
order without preparing a counted root. Give `encode` the key, fixed
chronological prefix, fuel per counter invocation, and suffix word, along
with the suffix length as its first argument. A zero bit visits the next
state directly. At a one bit it counts the earlier zero interval and adds
the structural count minus its roof exclusions. The structural leaf test
and the complete word's exclusion receipt decide admission. The proof uses
only the zero intervals skipped by this word and that leaf. With exact
canonical receipts it gives the retained reference rank. The digit
law derives the decoder's eleven-digit bound using a canonical bound on
the retained capacity. Run `make codec-roof-rank` for the matched native
comparison, including rejection and resource outcomes.

[CodecRoofSelect](Tetris/CodecRoofSelect.bend) decodes the same IDs
without preparing a counted root. Each step derives the retained zero
interval from its structural count and exact removal receipt. If that
interval has no exclusions and contains the ID, the structural decoder
finishes the suffix. Otherwise the sparse walk continues. The complete
word must be admitted, and the index left after the walk must be zero.
The canonical digit guard runs before any query. Using the same counted
reference and exact receipt premises as the encoder, the checked public
laws recover both the original word and the original canonical digits.
Run `make codec-roof-select` for the differential round trips and four
boundary controls.

[CodecRoofSpectrum](Tetris/CodecRoofSpectrum.bend) prepares the upper
geometry once for any fitting prefix. The plan is tied to its key and
fuel and holds the upper spectra of the seven-row correction tree.
`read` checks that the target has identical required and forbidden
upper cells in every column. It then weights those spectra using the
target's lower masks and performs the same correction subtractions.
The proof checks that the shared upper masks preserve both the column
options and the skipped row penalties. It equates the complete
receipt with the ordinary charged correction, including deferrals.
Use `make codec-roof-spectrum` to compare the prepared and independent
routes on three lower prefixes. Preparation computes the whole tree
and can spend extra work when an ordinary run would defer early.

[CodecRoofSpectrumRank.encode](Tetris/CodecRoofSpectrumRank.bend) is a
drop-in option for the sparse roof encoder. It retains one prepared
spectrum tree across successive lower-bit intervals of the current
column. The counter only tries reuse on its large-product route and
checks both upper masks before reading the tree. A mismatch replaces
the single saved tree. The [cache laws](Proofs/CodecRoofSpectrumCacheLaws.bend)
check the exact adaptive receipt and the cache invariant. The
[encoder laws](Proofs/CodecRoofSpectrumRankLaws.bend) check that every
key, prefix, word and fuel gives the ordinary sparse result, including
deferred and rejected queries. `make codec-roof-rank` compares all three
encoders and runs the sparse and cached guards.

[CodecRoofSpectrumSelect.decode](Tetris/CodecRoofSpectrumSelect.bend)
uses the same cache and prefix query. It reuses the existing zero-interval
decision, structural shortcut, and checked leaf outcome. The
[decoder laws](Proofs/CodecRoofSpectrumSelectLaws.bend) equate the full
returned outcome with ordinary sparse selection for every key, prefix,
ID and fuel. Together these equalities transfer the ordinary sparse
round-trip laws under their identical interval and leaf premises.
`make codec-roof-select` checks all three decoders against the same boards.

The [prefix-block rank laws](Proofs/CodecRoofColumnRankLaws.bend) prove
that reading a whole prefix block can return its skipped mass and
descendant table, after which suffix ranking gives the original ID.
The matching comparison law says to compare the lower blocks only
when the upper blocks agree. A rank by whole columns can therefore
charge the strict upper-byte interval and the equal-upper lower interval
as disjoint cases. The skipped-mass partition checks that the structural
mass before any block is exactly the sum of the removed and retained
mass before it. Reading another block adds exactly its skipped mass in
the descendant table, even when the target board is absent. The native
[CodecRoofUpperRange.count](Tetris/CodecRoofUpperRange.bend) filters
the byte schedule for one column before running the charged correction.
It accepts a fitting prefix, a zero-based column and an exclusive upper
byte bound. The [schedule laws](Proofs/CodecRoofUpperRangeLaws.bend)
check exact occurrence counts in the restricted column and preservation
of every other column. The [range partition](Proofs/CodecRoofRangeAddLaws.bend)
checks additivity at any chosen column, including all earlier and later
columns and their lower completion weights. The [forced-row laws](Proofs/CodecRoofRangeMasksLaws.bend)
show that byte narrowing and row restrictions can be applied in either
order. The range also preserves the original scheduler limits.
The [range correction](Proofs/CodecRoofRangeCorrectionLaws.bend)
checks the actual recursive scan and its zero shortcuts conditional on
canonical native leaf counts. The [empty-option leaf](Proofs/CodecRoofRangeEmptyLaws.bend)
has exact zero native and reference counts at any fuel. The [range digits
law](Proofs/CodecRoofRangeDigitsLaws.bend) checks normalized native digits
through the narrowed charged scheduler and its lower-band join. The
[weighted value law](Proofs/CodecRoofRangeMeasureLaws.bend) checks
every exact nonempty receipt against the same physical option schedule
under the stated arithmetic equations. The [range ceiling
law](Proofs/CodecRoofRangeCeilingLaws.bend) checks that the weighted
population fits the existing raw-leaf budget of `2^291`. The
[canonical leaf law](Proofs/CodecRoofRangeLeafLaws.bend) supplies the
arithmetic equations with the configured operations and combines
them with normalization and the count bound. Every exact leaf
matches the forced-row population at any supported scan depth.
The [configured range law](Proofs/CodecRoofRangeConfiguredLaws.bend)
uses these receipts at every leaf and proves that the guarded
`count_config` returns the canonical seven-mixed-row count on
completion for every fitting full-height prefix, selected column,
upper bound, hole cap and fuel allowance.
The [correction additivity law](Proofs/CodecRoofCorrectionAddLaws.bend)
lifts a split at all forced-mask leaves through every mixed-row depth.
It provides the row-correction step of counting a smaller complementary
byte interval from a prepared parent count. The [byte order
laws](Proofs/CodecRoofByteOrderLaws.bend) bound the big-endian value
of any typed bit word and equate numeric comparison to the codec's
prefix comparison. Reversing a bottom-first physical word preserves
its numeric value under the big-endian interpretation. The native
shift by twelve gives the numeric value of that ordered eight-bit
upper block on any playable column. This block equals the first eight
bits of the whole column in codec order, and the strict cutoff checks
the same decision in both representations. The [prefix mass
laws](Proofs/CodecRoofPrefixMassLaws.bend) prove that a strict lexical
cut in any exact word population counts precisely the union of
skipped reference subtrees. The [upper word filter
laws](Proofs/CodecRoofRangeWordsLaws.bend) prove that narrowing the
production options exactly filters the original upper-layout list in
each histogram bin. The list retains its order and multiplicity.
The [range readout law](Proofs/CodecRoofRangeReadoutLaws.bend)
checks that the narrowed seven-row model weights these layouts by
the original lower completion counts.
The [range pair law](Proofs/CodecRoofRangePairsLaws.bend) proves that this
weighted sum is the exact count of accepted upper and lower layout pairs.
It counts each selected upper word once for every matching lower layout and
adds the disjoint hole and parity bins. Run `make verify-roof-range-pairs`.
The [physical range laws](Proofs/CodecRoofRangePhysicalLaws.bend) recover the
same pairs from the corresponding full boards and preserve each cutoff
decision. The seven-mixed-row range model therefore counts precisely
the original physical exclusion population whose requested upper byte
is below the bound. Run `make verify-roof-range-physical`.
The [native physical receipt law](Proofs/CodecRoofRangePhysicalReceiptLaws.bend)
composes this result with the actual guarded range correction. Each exact
receipt carries the canonical count of those physical boards. Run
`make verify-roof-range-physical-receipt`.
The [word-order laws](Proofs/CodecRoofRangeWordOrderLaws.bend) identify the
selected native byte with the first eight bits of the corresponding codec
column at any position. When that column begins a suffix, its upper bits are
also the first eight bits of the suffix.
The [alignment laws](Proofs/CodecRoofRangeAlignedLaws.bend) identify the
selected column's offset with the length of a column-aligned route. The
[prefix transport law](Proofs/CodecRoofPrefixMassTransportLaws.bend) then
preserves an exact count when matching full words are replaced by their
unread suffixes.
The [prefix-scope laws](Proofs/CodecRoofWordScopeLaws.bend) prove that
rules agreeing on all words in the prefix give the same whole counted
subtree. In particular a temporary fixed-prefix filter can be erased
from every leaf without changing the skipped weights used by rank.
The [physical word mass law](Proofs/CodecRoofRangeWordMassLaws.bend)
combines those results at an aligned full-height column. The strict
cutoff on the actual board population equals the mass skipped by the
ordinary reference walk. Run `make verify-roof-range-word-mass`.
The [native rank receipt law](Proofs/CodecRoofRangeRankReceiptLaws.bend)
composes the guarded production count with that result. At a fitting
column boundary, every completed strict upper-byte range query carries
exactly the canonical weight skipped by reference rank. Run
`make verify-roof-range-rank` separately.
The [rank subtraction law](Proofs/CodecRoofRankSubtractLaws.bend) uses
the structural rank and the total number of earlier removed words to
give the exact retained reference rank. The correction rejects words
outside the retained language, including excluded words that still have
a structural ID.

[CodecRoofMemo](Tetris/CodecRoofMemo.bend) keeps the whole enclosing plan
available while preparing several prefix paths. Open a plan produced by
`CodecRoofDense.focus_with(~CodecRoofBound.exact_charged, ...)` with
`open(remaining, plan)`. Each successful
`warm(steps, remaining - steps, prefix, cache)` returns a plan with the
new path installed. Use that plan for another hint or call `encode` and
`decode` with the original suffix length. Each stored node contains the
ordinary split receipt and two cache children. Warming reuses common
ancestors, adds at most one split node per hint bit, and stops when the
excluded mass is zero. An unprepared subtree uses the ordinary dense
walker. A deferred warm returns no replacement plan.

The [cache laws](Proofs/CodecRoofMemoLaws.bend) prove that opening and
successful warming preserve readiness. A ready cache gives exactly the
ordinary encoder's and decoder's outcomes, including capacity guards,
with the same backend, radix, key, prefix, and fuel. This proof reuses
the ordinary split operation. Its result is valid independently of the
proof that an adaptive backend's counts equal the physical population.
Run `make codec-roof-memo` for two overlapping hints, a query entering
an unprepared branch, and malformed and out-of-range ID checks.

[CodecRoofRetry](Tetris/CodecRoofRetry.bend) is an opt-in counter for
requests that defer at a fixed per-call fuel. `exact(depth, key, prefix,
fuel)` retries deferred nodes on both next-bit prefixes, up to the
smaller of the requested depth and remaining bit count. It combines
a split only when both children return exact counts. Each probe has
the original per-call fuel. At depth `d` there are at most
`2^(d+1) - 1` backend calls. To use it for plan creation and queries,
pass the same `~CodecRoofRetry.exact(depth)` to the dense
`focus_with`, `encode_with`, and `decode_with` functions.
The [retry proof](Proofs/CodecRoofRetryLaws.bend) checks canonical exact
results from sound backend receipts, exact prefix sums and the digit
capacity premise. The source law derives that evidence for the actual
depth clamp from local laws on prefixes of the key's width. Run
`make codec-roof-retry` for the low-fuel count
and rank/select fixture.

The [cap-gap count](Proofs/CodecCapGapLaws.bend) treats a candidate
gapped column's unread slots as an upper group and a lower group.
If exactly two holes are needed and one must fall in the upper group,
count pairs with both holes in the upper group plus the product of
the group sizes. The checked recurrence counts the same pairs by
their higher hole. At the 20-row root the groups contain three and
sixteen slots. For two separated columns, shift the right column by
one to obtain an ordinary pair from one fewer column slot. The
position law checks validity in both coordinate systems and the
same count by the rightmost column. Either column can hold the
holes. The product gives 3,672 candidate layouts at 10×20 with two
holes. These count laws describe the pattern's size. For a partial
column the counter also keeps a hole quota of at most two and a flag
for a previous upper gap. Its two branch laws and terminal law pin
the exact number of suffix completions for each of those states.
A second count tracks which labelled columns remain to be placed
and whether the next column is adjacent to the previous one.
Its checked split weighs a gapped column by its hole-mask count.
While a column is open, the empty, solid, and gapped outcomes carry
the corresponding continuation counts. The first-cell, upper-cell,
lower-cell, and closing equations connect the two counters. The
board-prefix cursor applies those equations while it advances one
bit and switches between open and completed columns. The terminal
cursor has weight one exactly when it accepts the pattern.

[CodecCapGapWide](Tetris/CodecCapGapWide.bend) applies the pattern to
the 10-column, 20-playable-row, 20-coded-row keys with a hole cap of
at least two. Every member had no predecessor in the exhaustive
full-height scan. The encoder subtracts the number of excluded boards
that precede the input. The decoder subtracts the excluded weight
from each branch and returns to the structural decoder as soon as the
current prefix has no exclusions. A prepared plan stores no board IDs
or exclusion table. The [set-difference law](Proofs/CodecDifferenceLaws.bend)
proves the exact retained count at every prefix by subtracting the
intersection of the admitted and excluded classes. Other keys use
the structural encoder and decoder.
Use the new module for the refined ID format and the original wide
module for previously stored structural IDs.

Run `make codec-cap-gap` for the native rejection and round-trip
checks. The built checker takes an `audit` argument to repeat the full
predecessor scan for the family. The ordinary proof gate checks the
count laws and the completeness implication. The exhaustive scan is
a native evaluation of the finite family, and a direct symbolic
no-predecessor proof for the pattern remains open.

The same [reachability laws](Proofs/CodecReachabilityLaws.bend) also
give a route to larger exclusions. If every valid predecessor of
an excluded layout is itself excluded, and the empty board is
outside that family, a legal history cannot enter the family.
The checked implication allows local predecessors inside the family
and is independent of the choice of family predicate.

`CodecReachability.scan_where` accepts a reusable predicate on the target
and candidate parent. It applies the predicate after finding a matching
board replay. The filtered completeness law requires the same capped,
live, normalized, packed parent and an exact successful play, plus a true
predicate on that target-parent pair. A false result then rules out such a
predecessor. For a closure check, use a predicate that accepts parents
outside the candidate family. The scan uses board equality and drops bag
restrictions during its replay. The history argument supplies the actual
draw sequence. Run `make codec-reachability` for the native controls.

`codec_no_escape_scan_backward_closed` requires a false full-height
escape scan for every member of a supplied family. It converts that
premise into backward closure for normalized, live, packed parents
with valid bag masks. Combined with an empty board outside the family,
`codec_game_history_avoids_closed_family` then rules out reaching that
family from a new game. For a pair of named boards,
`codec_two_board_pair_scan_reduction` reduces the premise to the two
endpoint scans. The native pair control replays an O drop between its
members and finds no outside parent for either. The ordinary check
covers the exact replay and the conditional reduction.

The larger candidate pattern has two nonadjacent height-20 columns, one
solid and one with two holes. The highest hole is at row `y` in 16–18.
The eight ordinary columns have solid heights in `0..y`, an even total
height and at least one empty column. Each bucket combines 72 ordered
cap positions, `y` choices for the second hole, and the bounded even
height-word count. `CodecArithmetic.count_only` computes its four
parity and empty-column counts without saving a suffix chain. The
[arithmetic laws](Proofs/CodecArithmeticLaws.bend) connect its weights
to the checked hole-free table. Run `make codec-height-count` for the
native differential and the three bucket counts. The codec uses the
smaller audited exclusion through `compile` and `prepare`.
The opt-in `compile_family` and `prepare_family` select a distinct
ID format for the same applicable keys. They sum the three fixed-hole
bucket masses, use the common rank and select subtraction, and fall
back to the structural path when a prefix has zero exclusions.
The plan keeps the structural cursor and a format tag. Bend checks disjointness through the equivalent whole-board grammar.
The whole-board witness connects accepted words to the full-height
geometry. The public rank and select laws verify dense IDs. Use the family format
for experiments and record the entry point used whenever IDs are saved.

`make codec-cap-gap` checks both formats. `make codec-cap-family-bench`
times the standard 10×20 two-hole key on two sets of 36 boards.
One set samples spaced structural IDs. The other samples consecutive
retained IDs near the O-lift exclusion control. The runner measures plan
build, encoding and decoding separately, checks that every decoded
board equals its input, and runs each workload in A/B/B/A order.
Process timing includes input generation outside the query timers.

`codec_two_cap_geometry_backward_closed` proves that the broader
geometry is closed under full-height predecessors. Its fixed positions
are separated by at least one column, both occupy row 19, and every
ordinary column is no higher than the specified hole row in 16–18.
The gapped cap misses that row. Ordinary columns need only meet the
height bound in the closure proof. The exact `counted_member` predicate
adds the solid cap, exactly two holes in the gapped cap, and the ordinary
solidity, parity and empty-column tests. Empty is outside every fixed
pattern, and `codec_counted_two_cap_unreachable` applies the history
induction to the counted subclass for every pattern.
`codec_split_two_cap_unreachable` applies the same induction when
the lower hole belongs to the other cap. The highest hole still
fixes one role and the other cap stays filled at that row. Each cap
has one hole, the ordinary constraints stay the same, and the two
caps together cover every row. The same choices of labelled cap
positions, lower hole and ordinary heights give the same bucket
sizes by a direct counting argument. The [split prefix
laws](Proofs/CodecCapSplitLaws.bend) verify a cursor that swaps the
two branches at the highest-hole role bit and reuses the standard
counter. The native `make codec-cap-prefix` oracle compares complete
masks and checks every prefix in both reduced buckets. The scanner
agrees with the whole-column grammar, with only the role bit
interpreted differently. The [split physical
laws](Proofs/CodecCapSplitPhysicalLaws.bend) recover both ceiling
cells and the designated hole on the decoded word. They apply the
same full-height backward-closure theorem to every word accepted by
a split bucket. The [disjointness laws](Proofs/CodecCapSplitDisjointLaws.bend)
cover all six buckets at every prefix. An original word has a solid
cap, which every split bucket rejects. Among split words in different
buckets, the designated higher hole lies in the band required to be
filled by the lower bucket. The [split column laws](Proofs/CodecCapSplitColumnLaws.bend)
give each split cap a height of 20 and a population of 19. One covers
every row except the designated hole, and the other covers that hole.
The [catalog inclusion law](Proofs/CodecCapSplitStatsLaws.bend) combines
these facts with the ordinary heights to prove that every accepted split
word satisfies the structural rule for any hole budget of at least two.
The opt-in `compile_mixed` and `prepare_mixed` select a distinct
native ID format. The [mixed prefix laws](Proofs/CodecCapMixedLaws.bend)
check the sum of the six bucket counts at every prefix, and the
[mixed safety laws](Proofs/CodecCapMixedSafetyLaws.bend) connect the
union to structural membership and full-height unreachability.
The [dense reference laws](Proofs/CodecCapMixedDifferenceLaws.bend)
check exact structural subtraction and inverse rank and select for
the retained language. The [native query laws](Proofs/CodecCapMixedQueryLaws.bend)
connect the mixed skip walk and its natural-number rank correction
to that reference at every valid prefix. Both codec formats use
the same [counted exclusion walk proof](Proofs/CodecExclusionWalkLaws.bend).
The [mixed decoding law](Proofs/CodecCapMixedSelectLaws.bend)
applies the [shared filtered selection proof](Proofs/CodecExclusionSelectLaws.bend)
at every valid prefix. It requires exact canonical structural
branch weights and matching leaves, a canonical index, and an
initial removal count within two digits. The mixed root bound
supplies the last premise at the production radix. The
[wide rank laws](Proofs/CodecWideRankLaws.bend) verify the native
structural rank's value and digit validity under the same exact
count invariant. Its digit bound permits one extra digit per bit.
The [compiled capacity laws](Proofs/CodecCapCompileLaws.bend) connect
the native empty-prefix plan to both exact exclusion partitions. For
each 10×20 carrier with at least two allowed holes, the counted and
mixed compilers store the exact retained capacity in canonical digits.
Each filtered plan also keeps the exact root exclusion count so both
queries reuse it. The shared native guard accepts precisely canonical IDs
strictly below the compiled capacity. The
[public decode laws](Proofs/CodecCapDecodeLaws.bend) use that guard and
the production prefix weights to prove that both counted plans return
the retained reference word at each admitted index. The actual decoder
returns `None` for malformed and out-of-range indices. The public
entry calls the radix-aware implementation at the configured radix.
The [public encode and inverse laws](Proofs/CodecCapEncodeLaws.bend)
check the encoder against the retained reference on every board. The
exclusion walk bounds the skipped count by the compiled root exclusion
count. The rank partition bounds it by the structural rank, so native
subtraction gives the exact retained rank and preserves canonical digits.
The encoder rejects an excluded word before computing its structural
rank. Both public round trips check, including equality of the returned
digit sequence. Run `make verify-cap-compile`, `make verify-cap-decode`
and `make verify-cap-encode` for the proofs, `make codec-cap-gap` for the
native controls, and `make codec-cap-mixed-bench` for matched queries.
The same physical geometry permits one hole in a shorter ordinary
column, a solid cap, and one cap whose only hole is at `y`. The
native prefix probe also projects that family. For each height `h`
from 2 through `y`, the ordinary defect contributes `h-1` possible
hole positions. The other seven ordinary columns must include an
empty column and have the same parity as `h`. The calculation sums
these choices over eight possible defective columns, 72 labelled
cap positions and the three highest-hole rows. It reports a capacity
projection for this additional family.
`codec_one_hole_two_cap_unreachable` applies the same geometry
to the solid cap and a cap with only the designated hole.
The ordinary heights must sum to an odd number to yield even
board occupancy. Run `make codec-cap-one-hole` for the native
capacity projection at the 10×20 one-hole key.

At a whole-column boundary, the [cap-role laws](Proofs/CodecCapGapLaws.bend)
factor a larger candidate weight into the number of remaining labelled
cap arrangements and a bounded height-word count on the ordinary slots.
The first-column partition accounts for the gap multiplicity and resets
cap adjacency after an ordinary column. Both branches use the same
height weight helper. The ordinary-first branch includes the extra
height in its profile. The native height-count target
also checks these weights against an exhaustive option enumerator over
bounds and gap counts 0–2 and widths 0–4, for every role, parity and
empty-column state.

For an open ordinary column, a zero-only top prefix leaves heights
from zero through the number of unread rows, capped by the bucket.
The open-column laws reduce the full bound to the ordinary-first
count and split each next bit into a smaller height range and one
fixed positive height. A zero height supplies the required empty
column. A positive odd height toggles the parity of the suffix.
The positive-height helper obtains that parity through the existing
arithmetic test and its checked agreement with the structural parity.
The native oracle checks smaller height caps against direct option
enumeration.

A candidate gapped cap with its upper cells and highest hole fixed
requires exactly one more zero among its lower rows. The checked
`codec_cap_gap_fixed_highest_hole_lower_suffix_count_exact`
reuses the existing zero-hole and one-hole suffix states. A
second hole already in the prefix leaves one completion. Otherwise
the suffix count is its unread length. The corresponding
`codec_cap_gap_fixed_highest_hole_lower_prefix_split_exact`
partitions this count at its next bit. The native oracle enumerates
every split of a six-bit lower word.

The fixed-y cap prefix adds three readable stages for the forced
upper rows, role choice at the highest hole, and the lower
suffix of either cap role. Its checked bit split preserves the sum
of both children for any supplied solid and gapped continuation
weights. The terminal checks give the supplied role weight for a
complete valid column and zero for an invalid or incomplete gap.
The first bit of a candidate column splits the whole-column
weight into the ordinary-height prefix and the weighted cap
prefix. The checked `codec_cap_gap_fixed_y_top_bit_partition_exact`
takes both continuation weights from the existing role-aware
height count. In a 20-row column, the cap's top one leaves
`18 - y` forced rows above the role bit. The native runner checks
all three buckets. [CodecCapPrefix](Tetris/CodecCapPrefix.bend)
threads those states through whole-board prefixes in the codec's
top-first column order. Run `make codec-cap-prefix` to compare each
prefix against explicit mask enumeration on both 4×4 buckets and
check five paths at 10×20. The [prefix laws](Proofs/CodecCapPrefixLaws.bend) check the
terminal count and every readable local split, including clipping
above the height limit and closing a completed column.
[The language proof](Proofs/CodecCapLanguageLaws.bend) verifies that
every step consumes exactly one cell or rejects. This yields equality
with exhaustive decision-tree counts at every prefix for any fitting
rectangle and fixed hole row. The [whole-column law](Proofs/CodecCapColumnsLaws.bend) checks
the bit cursor against a direct word classifier. The class records
a bounded ordinary height, a solid cap, a cap with two holes at the
required levels, or rejection. The [whole-board grammar](Proofs/CodecCapBoardLaws.bend)
composes the column form with the labelled roles, vacancy and parity.
The [disjointness proof](Proofs/CodecCapDisjointLaws.bend) shows
that two different highest-hole buckets cannot accept the same
word. The [combined count law](Proofs/CodecCapUnionLaws.bend)
checks the executable sum against the union language at every
prefix of the actual 200-bit cursor. The [catalog mask laws](Proofs/CodecMaskLayoutLaws.bend)
connect top-down word chunks to the decoder's physical bits and
right-to-left column list. The [gapped-cap law](Proofs/CodecCapPhysicalLaws.bend)
uses the exact upper-mask and lower-hole witness to establish
row 19 occupancy and the designated missing cell in the decoded mask.
The same physical laws give the exact full solid-cap mask and the
low-bit mask and height bound for each ordinary column. The
[geometry witness](Proofs/CodecCapGeometryLaws.bend) recovers both cap
positions and the bound on all ordinary columns on the decoded board.
The [filter history law](Proofs/CodecCapHistoryLaws.bend) applies the
full-height backward-closure result directly to the production cursor.
The [catalog mask agreement](Proofs/CodecCapCarrierLaws.bend) verifies
that the structural catalog reads these same physical columns in
reverse. The exact height and population of each classified form are
checked. The [structural inclusion law](Proofs/CodecCapStatsLaws.bend)
uses the complete grammar and its accumulated statistics to establish
that every accepted word is in the base catalog. The
[retained prefix laws](Proofs/CodecCapDifferenceLaws.bend) subtract the
production exclusion mass from the structural reference count
at any prefix and prove a dense reference rank and select.
The [native exclusion-offset law](Proofs/CodecCapEarlierLaws.bend)
checks the production encoder's walk against the exclusion tree at
any valid prefix, including the zero-mass exit and right-branch
subtraction. The [rank correction law](Proofs/CodecCapRankLaws.bend)
proves that subtracting the native offset from the natural-number
structural rank yields the retained reference rank. The [digit subtraction
laws](Proofs/CodecDigitSubtractLaws.bend) check the operation used to
apply that correction and advance a right-branch index. The
[scalar subtraction law](Proofs/CodecCapRankLaws.bend) also checks the
filtered helper that lifts an exclusion count and subtracts it, including
the zero-count path. The [wide branch law](Proofs/CodecWideRouteLaws.bend)
checks the decoder's interval split and right-branch index when the
inputs are canonical and the child queries agree. The [structural
selection law](Proofs/CodecWideSelectLaws.bend) extends that result
through every bit and terminal test. It uses exact canonical prefix
counts and matching leaf acceptance as explicit premises. The
[filtered selection law](Proofs/CodecCapSelectLaws.bend) checks the
two-cap walk against the retained table, including empty exclusions
and right-branch subtraction. It derives the descendant subtraction
bounds from the checked partition and a two-digit bound at the start.
The [root width law](Proofs/CodecCapBoundLaws.bend) establishes that
bound for the actual starting cursor and radix. The [residual count
bridge](Proofs/CodecResidualReadyLaws.bend) derives decoder premises
from exact canonical numeric suffix counts against the residual
automaton. Its leaf agreement follows from the shared native cursor.
The same module verifies the actual zero counts of rejected
subtrees and exact canonical counts for the last four unread bits.
The [unrestricted arithmetic laws](Proofs/CodecFreeArithmeticLaws.bend)
verify that the wide and scalar calculations agree through the complete
unrestricted scan at symbolic radix factors. Longer live row-sweep
correspondence with the labelled residual language remains open.

### Shared zero-hole compiler

`CodecHoleFree.build(columns, rows)` constructs a reusable counted root
for the even-occupancy, zero-hole language with at least one empty column.
For positive dimensions, solid columns ensure there are no internal
empty rows. The empty column prevents every full row. The root uses the
usual column-major, top-first bit order and the existing rank and select
functions. This construction targets the even modulus used at standard
width ten.

Each layer builds four suffix modes for even/odd occupancy and whether
an empty column is required, plus a shared rejecting table. A zero before
the first one leaves the column height undecided. The first one fixes the
height, forces the lower cells to one, and reuses the corresponding suffix
mode. The compiler iterates over columns and heights, so no board-word
enumeration is needed. The current forced-column constructor rebuilds a
short chain for each height. The native runner builds the shared root once
and reuses it. The generic snapshot emitter still expands shared nodes in
its output.

The [hole-free laws](Proofs/CodecHoleFreeLaws.bend) check all stored counts,
exact acceptance against a column parser, and the dense rank and select
contracts for any width and height in the even-occupancy model. Complete
2×2 and 2×3 fixtures check the same acceptance leaves as the original
structural predicate, which determines the same fixed-order IDs. The
general structural-predicate bridge and the full Rust exclusion rules
are separate work.

Run `make codec-hole-free` to build and exercise 10×4 and 10×20 zero-hole
roots. The runner checks their counts against the Rust reference
(4,358,525 and 3,219,940,489,101), round-trips both ends of the interval,
and rejects the first ID outside it. Native resource and count-width
coverage for other configurations has yet to be established.

### Count-driven rank and select

`CodecCounting.rank` and `CodecCounting.select` specialize on a state type,
a bit transition, a terminal predicate, and a suffix-count function. The
transition receives the number of bits remaining after the next bit.
Rank adds the zero-branch count when it takes a one. Select uses that
same count as the split point. A provider can use arithmetic, a finite
table, or a combination of both. The query order remains column-major,
top-first and zero-first for the board providers.

The [counting laws](Proofs/CodecCountingLaws.bend) show that an exact
terminal count and an additive branch recurrence determine the count
at every suffix. With exact suffix counts, rank and select return the
same results as the full ordered reference tree, including rejection.
Each prefix owns a consecutive range of IDs with one position per admitted
completion. The zero-branch count sets the boundary inside that range.
This lets a compact count provider represent the same ordering as the full
tree without storing either the boards or their assigned IDs.

`CodecArithmetic.initial(columns, rows)` builds a small reusable profile
for the even-occupancy, zero-hole language. Pass it to
`CodecArithmetic.rank(bits, profile, word)` or
`CodecArithmetic.select(bits, profile, id)`, where `bits = columns × rows`.
The builder stores up to four natural counts per column boundary.
Terminal counts are implicit, and a ten-column build computes at most 40
count values. A zero-height column fulfills the empty-column requirement.
Each pair of positive heights contributes one even and one odd choice.
For `r` possible positive heights, the implementation multiplies the
pair weight by `r / 2` and adds one odd-height weight when `r % 2 = 1`.
The zero-height weight is included in either case. The same formula
handles a partly read column by substituting the remaining cap. Once
a one sets the height, only the forced ones can complete the column.
The parity toggle uses the remainder modulo two.

The [arithmetic laws](Proofs/CodecArithmeticLaws.bend) check all four
boundary counts and the initial cursor count against the shared
zero-hole tree for every width and row cap. They also check the
modulo-based parity toggle against the reference toggle for every
natural height. The fixture compares every word, every in-range ID and
the first out-of-range ID at 2×0, 2×2 and 2×3. The universal correspondence for all reachable query cursors
is still open. Run `make codec-arithmetic` for native probes at 10×4 and
10×20. The supported language here uses even occupancy and zero holes.

A closed-form option follows from the same height generating polynomial.
For cap `r`, let `P(x) = 1 + x + … + x^r` and `Q(x) = P(x) - 1`.
For `c` remaining columns, use `S(x) = P(x)^c` when the empty-column
requirement is satisfied and `S(x) = P(x)^c - Q(x)^c` when it is pending.
The even count is `(S(1) + S(-1))/2` and the odd count is
`(S(1) - S(-1))/2`, since evaluation at `-1` subtracts the odd
coefficients. This is a candidate for a table-free implementation or a
tiny table of powers. The current provider uses a recurrence across
columns and the closed form within each column. For another occupancy
modulus `m`, each full group of `m` positive heights contributes one of
every residue. This gives the same partial-height count method with
`r / m` complete groups and at most `m - 1` remaining heights.

### Modular zero-hole codec

`CodecModular.compile(key)` returns a reusable `Compiled<key>` for a
supported zero-hole key. Its occupancy modulus comes from the catalog
rule for the width. Use `capacity(key, compiled)`,
`encode(key, compiled, board)` and `decode(key, compiled, id)`. Boards
use the same column-major, top-first word order. The compiled type
retains the full key, including the playable height.

The profile holds two sets of `m` counts per column boundary, one for
each empty-column requirement. A height `h` sends the remaining
required residue `r` to `(r - h) mod m`. All positive heights in one
group of length `m` visit each residue once. Rank reads one solid-column
height, then skips every smaller height using the grouped sum. Select
routes the zero height first, divides by the total positive group mass
to skip complete groups, and scans at most `m` weights to select a
height. The query still reads or writes the cells of the returned word.
Neither profile construction nor the query enumerates boards.

The [grouped-count law](Proofs/CodecModularLaws.bend) checks that the
closed-form sum equals a sequential sum for every cap and every choice
of one, two, or four weights. Complete small word and ID comparisons
cover all three moduli. The general board-language bridge and universal
rank/select equivalence remain open.

The guarded builder first checks the catalog geometry and zero-hole
budget. It then divides the native 48-bit limit successively by
`MAX_ROWS + 1`, admitting a key only when the full height-vector count
fits. This bound is conservative. The low-level `build` function is for
callers that already know the counts fit. The public decoder rejects an
out-of-range ID before computing any height offsets.

`make codec-modular` probes all three moduli, tests adjacent row caps
at the capacity guard, and compares actual IDs with the scalar
structural builder at 4×4 and the arithmetic codec at 10×4 and 10×20.

### Zero-hole codecs beyond 48 bits

`CodecZero.compile(key)` is the unified zero-hole constructor. It uses
the native codec when its guard accepts the key and the wide codec
otherwise. The returned keyed codec has one interface for
`capacity`, `encode` and `decode`. Counts and IDs use
`CodecWideCount.Count{high, low}`, denoting `high × 2^40 + low`.
A supplied ID must have `low < 2^40`. `from_nat`, `to_native` and
`show` bridge native values and decimal display.

The wide builder stores two residue profiles at each column boundary
and sums height groups with a two-limb scale and add. Unranking first
chooses whether to use the empty column, skips whole groups of positive
heights, and scans at most four weights to finish that column. The
group quotient uses native division when both operands fit. For a
wider operand it uses bounded binary search on the number of groups.

The [wide laws](Proofs/CodecWideLaws.bend) establish exact arithmetic,
canonical normalization, successful zero-hole construction at every
valid catalog geometry and the height-vector bound `32^14`.
These laws use mathematical naturals. Full wide-rank and select
equivalence and complete native intermediate bounds remain open.
`make codec-wide` exercises counts and IDs above 48 bits and both
backends of the unified constructor.

### Factored codec without a board table

`CodecFactored.compile(key)` binds the dimensions and hole budget. The
keyed plan stores the rules, initial state and capacity. Its `encode` and
`decode` specialize the same higher-order [count-driven rank and select](Tetris/CodecCounting.bend)
on a different suffix-count function. IDs retain the column-major,
top-first order. A compile-time key can be bound by a Bend template
without creating a generated catalog.

For each candidate final height, force all higher cells to zero. Use
inclusion–exclusion on empty and full rows at or below that height.
A term in this sum fixes selected whole rows to zero or one. Previously
completed columns and fixed partial-column cells disable impossible row events. For every term the
remaining columns are independent once hole counts and occupancy
residues are tracked. At column height `h`, the top cell is fixed.
With `b` forced holes below it and `f` free cells, exactly
`choose(f, j)` completions have `b + j` holes and `h - b - j` filled
cells. Multiply the first partial-column polynomial by one full-column
factor for each remaining column. Convolution adds hole degrees and
combines cell counts modulo the configured residue modulus.

The default compiled plan has constant-sized persistent data. Each term uses
coefficient vectors of length `(holes + 1) × modulus`, plus its
column monomials and recursion stack. This evaluates row constraints
and coefficient products without listing boards or all residual
prefixes. The worst-case number of row terms is exponential in the
height. The native constructor currently uses the conservative guard
`columns × rows + 2 × rows ≤ 48`. For catalog heights at least two,
the total number of signed terms over candidate heights is bounded by
`4^rows`, and each term counts at most `2^(columns × rows)` words.
These arithmetic bounds describe the design of the guard. Their Bend
proof and the partial-prefix and convolution correspondence are open.

The [row laws](Proofs/CodecFactoredLaws.bend) check pointwise cancellation
for any number of rows and lift it to sums of weighted completions.
`make codec-factored` checks complete small fixtures against the
original structural predicate, 10×4 ID samples against the residual
graph, and all stored 10×4 suffix counts against the count-only builder.
The universal count theorem is still needed before using this backend
for production IDs.

The optional `CodecFactored.compile_cached(key, coefficient_budget)`
stores cumulative polynomial powers for each final height, row
assignment and count of remaining full columns. It keeps the same
`capacity`, `encode` and `decode` interface. Only the first,
partially constrained column is generated at query time. With `j`
holes and residue `r` in that column, the lookup reads the suffix
number for at most `cap - j` holes and residue `need - r` modulo
the cell modulus. This takes one coefficient lookup per monomial. The row sieve selects
the height root once and descends the same trie as it collects the row
masks, avoiding a separate traversal for each final assignment.

The number of logical coefficient positions is
`(1 + 3 + ... + 3^rows) × columns × (holes + 1) × modulus`,
using the hole cap clipped to the board area. The budget counts
positions even when two vectors share storage and excludes trie, list
and runtime overhead. If the full
coefficient table exceeds the budget, construction uses the table-free
path. At 10×4 with two holes the full table takes 7,260 coefficients.
The native guard for the underlying arithmetic still applies.

The [cache laws](Proofs/CodecFactoredLaws.bend) prove that the height
root and every complete row-choice path yield the coefficients of
direct repeated multiplication for the selected masks and exponent.
They cover both outcomes of budgeted construction. A fitted cache
returns the direct vector and an over-budget cache misses. The reported
coefficient count equals the actual payload length and respects the
budget.

The [convolution laws](Proofs/CodecConvolutionLaws.bend) prove the
arithmetic step used by the cache. Summing exact-hole products through
a cap gives the same result as reading the cumulative suffix
coefficients for each first-column term. The proof covers a term that
spends exactly the cap and therefore needs the zero-hole suffix
bucket. It verifies indexed reads from the actual flat table and
checks that taking cumulative hole counts commutes with a column
product across the entire coefficient table. Induction extends the
equality to any exponent. Cache construction now computes subsequent
powers directly from the cumulative seed and shares that seed across
the row assignments of a height. The checked power lookup still
returns the prefix of the corresponding exact-hole power. The
convolution and prefix table builders share one indexed tabulation
function.

The [factor-order laws](Proofs/CodecFactorOrderLaws.bend) prove that a
column factor can move across any number of repeated factors at a
common table cap. The residue calculation implements backward steps
around the residue cycle. The generated terms have canonical
residues, and the monomial proof accounts for spending the entire
hole budget or exceeding it.

The table-free path uses cumulative coefficients for canonical query
residues. Its exact-product branch supplies a direct comparison, and
the checked law equates the two executable branches for normalized
factors. The [cap laws](Proofs/CodecCapLaws.bend) prove that trimming
the cap filters the generated term list in order and that one or
many multiplications preserve all coefficient positions through the
smaller cap. The product law combines this with budgeted height,
row-choice, and exponent lookup. For a smaller query cap and a
canonical residue, the product agrees with on-demand computation
whether or not the larger table fits the preparation budget.

`CodecFactored.restrict_holes(source_key, holes, source)` creates a
codec for `CodecFactored.with_holes(source_key, holes)` from a source
returned by the constructor. It reuses the same cache at the same
geometry and recomputes capacity from the new initial state. The
requested budget must be at most the source key's. Each resulting
codec uses the dense order for its own key. `make codec-factored`
compares reused zero- and one-hole plans from the same two-hole
cache against the 10×4 reference.

Every live suffix query checks the prepared table's height, suffix
exponent, hole cap and modulus once before the row sieve. An
uncovered query computes the suffix on demand. The modulus must be
positive and must match the stored modulus for a cache hit. The
[cache domain laws](Proofs/CodecCacheDomainLaws.bend) prove that
the row sieve preserves both tally components and that any cache
returned by preparation gives the same suffix count on every state.
The equality extends to `plan_with` capacity, encode and decode.
Thus a reused table preserves the on-demand codec's answers,
including out-of-range rejection. `CodecFactored.compile_reusing(key,
source_key, source)` binds a different supported geometry to the
table in a constructed source plan and applies the same query guard.
Compatible smaller rectangles can use the shared table. Each plan
computes the capacity and ID order of its own key. The laws compare
factored evaluations.

For a fixed legal column height, choose the hole positions among the
free lower cells. The [binomial laws](Proofs/CodecBinomialLaws.bend)
show that filling `free` cells with `j` holes has exactly
`C(free, j)` distinct bit words. Starting from `C(free, 0) = 1`,
the executable column writer obtains the next weight by multiplying
by `free − j` and dividing by `j + 1`. Bend checks the quotient and
zero remainder, plus the ordered list of terms through the clipped
hole cap. The reference choice table appears only in the proofs.
The executable generator uses a single running coefficient and the
output term list. The column path checks that forced holes already fit
the cap before invoking the writer.

The remaining correspondence must show that the bit masks and
reconstructed prefixes supply the right free and forced cells, and
that the combined factors count the structural board language.

### Row-sweep compiler

The [catalog leaf law](Proofs/CodecResidualLeafLaws.bend) equates the
initialized streaming rule with the original structural predicate for every
complete board word under every valid catalog key. The proof reads the same
columns in the two orders, identifies their row masks, occupied-cell count
and hole count, and uses the checked natural budget and residue gates. The
common-row mask can start with ones only in the configured height because
the first complete column restricts the old all-ones seed to those same bits.

The [counted reference laws](Proofs/CodecResidualTreeLaws.bend) lift that
leaf equality to the full counted trees. The
[raw prefix law](Proofs/CodecCatalogShortLaws.bend) identifies the entire
counted subtree after native replay of any fitting chronological prefix
with the original catalog subtree. The equality preserves child order,
node weights and leaf decisions, including rejected prefixes. The mass
law follows by taking the count of that same subtree. This gives the
native rank and select proofs one reference for both weights and leaves.

Both row-sweep constructors bind one key and expose `capacity`,
`encode`, and `decode`. Use [`CodecRowSweepWide.compile(key)`](Tetris/CodecRowSweepWide.bend)
for any valid catalog key. Its IDs are `CodecDigits.Number`, with
`CodecDigits.from_nat` and `CodecDigits.show` for scalar inputs and
decimal output. [`CodecRowSweep.compile(key)`](Tetris/CodecRowSweep.bend)
provides the scalar `Nat` interface for keys of at most 47 cells.
The wide constructor also uses scalar counting for suffixes of at
most 47 cells before lifting their counts into the ID representation.

The shared transfer counts suffixes by scanning top to bottom.
Completed columns give the row union and intersection. The first
unfinished column has a partially fixed mask, and later columns
are interchangeable for counting. Each row chooses how many
already-started untouched columns get a hole and how many
unstarted columns receive a first cell. The independent choices
multiply their binomial weights. The transfer rejects a full
row or an empty row below an occupied row. The [grouped row laws](Proofs/CodecRowSweepLaws.bend)
check that the hole loop visits exactly the affordable active-column
counts, that each new-column count keeps the active count and population
in range, and that the post-row residue and spent budget give an in-range
destination slot. The [native deposit law](Proofs/CodecRowSweepDepositLaws.bend)
shows that an admitted row updates exactly the logical destination under
the allocation and coordinate bounds. Every other in-range read and the
array's depth are preserved. The [transfer laws](Proofs/CodecRowSweepTransferLaws.bend)
show that a rejected branch contributes zero and the actual two choices
for the distinguished column add their exact sum at each observed slot.
The proof uses a natural valuation of the array's coefficient type under
the stated addition law. The [group walk laws](Proofs/CodecRowSweepGroupsLaws.bend)
connect both native nested loops to binomial-weighted natural-number sums at
each destination. The outer loop weights holes among already started
columns and the inner loop weights first cells among unopened columns.
The source dispatcher uses the checked decoded bounds to supply the
loop premises. Its cutoff includes exactly the affordable dropped counts.
The [layer laws](Proofs/CodecRowSweepAdvanceLaws.bend) sum the dispatcher's
weights over the full source table into the actual fresh target layer.
The [tally laws](Proofs/CodecRowSweepFinishLaws.bend) relate the native
final accumulator to the sum along its selected residue lane. These
numeric laws assume addition and scaling preserve the coefficient
valuation. The [seed law](Proofs/CodecRowSweepSeedLaws.bend) verifies one
empty history and zero mass in the other logical bins. The [matrix
laws](Proofs/CodecRowSweepMatrixLaws.bend) express each native row as a
natural-number matrix applied to the source coefficients. The matrix
depends on the row masks and budgets. A sound zero shortcut does not
affect its result. The [whole-scan laws](Proofs/CodecRowSweepScanLaws.bend)
maintain a pure natural coefficient vector through every production row,
starting from the verified seed. The [tracked count
law](Proofs/CodecRowSweepTrackedLaws.bend) reads the requested residue lane
from that vector and identifies it with the result of the actual tracked
count path under the allocation and arithmetic premises. The [backend
laws](Proofs/CodecRowSweepTrackedArithmeticLaws.bend) discharge the numeric
premises for the scalar operations and for the wide operations at
symbolic radix factors. Direct specialization at the configured wide
radix exceeds the ordinary checker's stack. The [labelled choice
laws](Proofs/CodecRowSweepLabelsLaws.bend) count concrete suffix rows for
an arbitrary started-column mask. Every physical row has a unique
dropped-and-opened group, and every group's dense tree has the product of
the two binomial sizes. The [physical population
laws](Proofs/CodecRowSweepLabelStatsLaws.bend) connect those group sizes to
the union of active columns, the row's cell count and the available
started and unstarted columns. The [physical row
laws](Proofs/CodecRowSweepPhysicalLaws.bend) equate each labelled row's
guard and destination with the grouped operation for either value of the
distinguished cell. Affordable physical rows fit the exact group ranges.
The [labelled matrix laws](Proofs/CodecRowSweepLabelMatrixLaws.bend)
replace each entry's binomial factors with counts of concrete row words
and identify each group term with its common physical contribution times
its cardinality. The [direct row
enumeration laws](Proofs/CodecRowSweepRawLaws.bend) identify each matrix
entry with a sum over all physical suffix words. They exchange the
finite quota and word sums, recover the unique in-range group for each
word, and show that a word cut off by the hole budget contributes zero.
The [word enumeration](Proofs/CodecRowWordListLaws.bend) covers each typed
row once. The [concrete sweep laws](Proofs/CodecRowSweepHistoryLaws.bend)
retain the exact started mask and emit one successor occurrence per admitted
row choice. Each projected successor packs into an in-range slot and decodes
back to the same active count, distinguished-column flag, hole count and
residue. Repeated expansion from the empty prefix preserves this invariant
for every layer. The histogram after one full expansion equals the sum of
the grouped matrix contributions of its source occurrences. The
[slot population law](Proofs/CodecSlotPopulationLaws.bend) groups these
contributions by logical address and preserves every repeated occurrence.
The [projection laws](Proofs/CodecRowSweepProjectionLaws.bend) transfer the
identity through the actual seed, every natural matrix update and the final
residue tally. Under the tracked arithmetic and allocation contracts,
the executable count gives this tally of concrete row occurrences.
The [residue acceptance law](Proofs/CodecRowSweepAcceptanceLaws.bend)
identifies the final tally with a direct test of each occurrence's recorded
residue. The residue lane visits the interval of legal ordinals once, and
each occurrence contributes one exactly when its residue matches.
The [row trace laws](Proofs/CodecRowSweepTraceLaws.bend) carry the full row
word, including the distinguished cell, at every accepted step. Erasing these
words preserves the exact original occurrence list and therefore its
residue tally. The [replay laws](Proofs/CodecRowSweepReplayLaws.bend)
establish the number of rows in every trace and recover its final physical
state by replaying the recorded words from the empty seed. Traces store the
rows from bottom to top and replay processes the tail before the last row.
The [occurrence law](Proofs/CodecRowSweepOccurrenceLaws.bend) proves that
every full sequence of row words occurs exactly once when replay succeeds,
and otherwise occurs zero times. The proof isolates the selected row
within its binary enumeration and uses replay to recover the same physical
state for every matching parent. The [rectangular word
laws](Proofs/CodecRowSweepWordsLaws.bend) prove that transposing these rows,
then writing each column top-first, gives an invertible layout with the
same physical masks the catalog reads. The [encoded population
laws](Proofs/CodecRowSweepWordPopulationLaws.bend) keep exactly one copy of
each catalog-order word whose replay succeeds with the requested residue.
The length of this population equals the physical sweep tally. The
[residue laws](Proofs/CodecRowSweepResidueLaws.bend) show that successful
replay records exactly the catalog population modulo the configured base.
The [prefix residue laws](Proofs/CodecRowSweepPrefixResidueLaws.bend)
verify the actual required-residue formula. With the prefix's exact
residue and the restored rectangle's occupied-cell split, the recorded
check equals the whole-board remainder test. The
[restored cell laws](Proofs/CodecRowSweepRestoredLaws.bend) derive that
split from the packed top of the partial column and the unread words.
The [live cursor laws](Proofs/CodecRowSweepLiveResidueLaws.bend) derive the
packed open column, completed-column intersection and union, and exact
prefix residue by scanning the supplied prefix.
They identify the resulting residue test with the catalog population of
the assembled complete board. The [row gate laws](Proofs/CodecRowSweepRowGateLaws.bend)
derive the catalog's row geometry by applying the native row guard across
the complete rectangle, including empty ceilings and the empty board.
The guard also gives the same row decision with completed-column flags
and the pending row population, given the same above-row occupancy.
The [row mask laws](Proofs/CodecRowSweepRowMasksLaws.bend) identify the
native decoder's four indexed bits and its strictly higher occupancy
with direct reads of bounded physical words.
The [completed-column laws](Proofs/CodecRowSweepCompletedLaws.bend)
recover the exact current row and occupancy strictly above it from
the closed prefix columns. On the pending side, the
[replay occupancy law](Proofs/CodecRowSweepStartedLaws.bend) gives the
columnwise union of rows already processed. The
[split-step laws](Proofs/CodecRowSweepSplitStepLaws.bend) combine both
regions to use the full-board row test while preserving the exact
saved replay state. The
[prefix replay laws](Proofs/CodecRowSweepPrefixGeometryLaws.bend) use
the native completed-column fold to align every row of the context.
They derive the native replay result by gating the fixed-bit and debit
replay with the catalog's row rule on the joined board. The
[hole geometry law](Proofs/CodecRowSweepHoleGeometryLaws.bend) relates
row debits to the physical column holes. The
[debit replay laws](Proofs/CodecRowSweepDebitReplayLaws.bend) prove both
the saved charge and exact agreement with one final catalog hole cap.
The [prefix admission law](Proofs/CodecRowSweepPrefixAcceptanceLaws.bend)
combines that test with the full board's row rule and the supplied
fixed masks. The [fixed admission laws](Proofs/CodecRowSweepMaskedAdmissionLaws.bend)
verify that the actual prefix factors enforce precisely the consumed
top slice of the first pending column. The unread lower cells and all
other pending columns can vary independently of this check.
The [live column laws](Proofs/CodecRowSweepLiveColumnsLaws.bend)
supply the same typed decomposition to the residue and hole proofs.
The [restored budget law](Proofs/CodecRowSweepLiveBudgetLaws.bend)
shows that the actual cursor's restored cap plus the completed columns'
charges equals the catalog cap clipped to the board area. The
[whole-board budget laws](Proofs/CodecRowSweepWholeBudgetLaws.bend)
show that prepending the completed columns to any packed continuation
adds exactly those columns' holes. The restored comparison on that
continuation equals the original catalog hole check on the assembled
word. This comparison applies to a live cursor at a valid key and is
independent of whether the continuation matches the fixed cells.
The [packed word laws](Proofs/CodecRowSweepWordsLaws.bend) identify the
catalog statistics with those of the exact grid consumed by replay.
The [live admission laws](Proofs/CodecRowSweepLiveAdmissionLaws.bend)
transport the packed-word test through the actual factor context.
The completed-column masks supply the joined grid's geometry, and the
hole comparison is the original cap on the assembled board word.
The [joined board laws](Proofs/CodecRowSweepBoardWordLaws.bend) show
that the completed columns and pending grid reconstruct exactly the
decoded full board word and give its exact catalog statistics.
The [catalog replay law](Proofs/CodecRowSweepCatalogReplayLaws.bend)
uses those statistics and the restored residue law to recover the
original catalog predicate on the same whole board.
The [restored fixed-cell laws](Proofs/CodecRowSweepRestoredFixedLaws.bend)
show that any packed candidate passes the actual fixed-cell check
exactly when its top slice matches the consumed slice. They compare
the physical bit lists after reversing the first column, so the order
in which the two word lengths are added does not affect the test.
Restoring the consumed slice therefore discharges the mask test for
every unread suffix. The [suffix buffer law](Proofs/CodecRowSweepSuffixBufferLaws.bend)
also shows that collecting the assembled full board gives the same
leaf buffer as collecting just the unread bits from the reference
route's saved prefix. The exact live replay law now compares directly
with that reference leaf. The [suffix population laws](Proofs/CodecRowSweepSuffixPopulationLaws.bend)
remove a supplied top slice by dropping the corresponding branch heads.
Occurrences of each unread suffix equal occurrences of its restored
word. If all source words share the fixed slice, removal also preserves
the list length. The [live occurrence law](Proofs/CodecRowSweepReferenceOccurrencesLaws.bend)
uses the actual encoded replay and an exact split of any unread word.
Its stripped population contains one occurrence when the reference
catalog leaf accepts, and zero otherwise.
The [live support laws](Proofs/CodecRowSweepReferenceSupportLaws.bend)
show that every recorded successful replay respects its fixed masks.
Decoding each emitted word and splitting its first column identifies
the consumed top slice, so removing that slice preserves the full
population's length. The [reference count law](Proofs/CodecRowSweepReferenceCountLaws.bend)
folds the exact unread occurrences against the original leaf rule
and saved prefix. The whole live replay population has exactly the
catalog subtree's count. Run `make verify-row-sweep-reference-count`
for the composed proof at the extended checker budget. The exponential
enumeration serves as a proof reference for the rolling table.

The [actual count-call law](Proofs/CodecRowSweepNativeCallLaws.bend)
identifies the quotient, remainder and restored factors supplied by the
production count at a typed nonempty live prefix. It covers the arguments
to both dispatch paths. The [tracked count composition](Proofs/CodecRowSweepNativeTrackedLaws.bend)
connects the actual tracked dispatch to the encoded physical population
and hence to the original catalog subtree. The companion dimensions law
gives the row, suffix, modulus and hole limits needed for the logical
table bound. The [packed array depth law](Proofs/CodecSlotDepthLaws.bend)
uses the actual unsigned shift decisions and proves that the array fits
every logical slot at a depth of at most 16. The composition supplies
that allocation proof, and the scalar specialization also
supplies the arithmetic equations. Run
`make verify-row-sweep-native-tracked` to check the composition.
The [untracked cutoff laws](Proofs/CodecRowSweepNativeUntrackedLaws.bend)
show that every restoration of the fixed top slice fits the original
catalog hole cap whenever either production cutoff disables tracking.
For the unread-cell cutoff, packing the fixed slice and the unread
column adds exactly the unread hole charge to the already paid charge.
The holes of untouched columns add independently. Run
`make verify-row-sweep-native-untracked` for both the restored and the
whole-board cap laws.

The [physical coefficient laws](Proofs/CodecFreePhysicalLaws.bend)
identify each bin of the actual untracked row loop with a sum over
explicit physical suffix rows. For each suffix the score tries both
first-column bits under their fixed masks and the row geometry test
used for started histories. The [weighted Pascal laws](Proofs/CodecWeightedPascalLaws.bend)
account for each physical filling once. At a valid catalog modulus and
destination the bin test is exact remainder equality.
The [physical convolution laws](Proofs/CodecFreeConvolutionLaws.bend)
connect a production untracked update to one sum over its prior residue
bins. Each term multiplies the prior mass by the exact physical row count
that reaches the destination residue. Before the update, the production
step inserts one residue-zero history if the leading-empty flag is set.
Run `make verify-free-convolution` to check the transfer composition.
The [explicit history laws](Proofs/CodecFreeHistoryLaws.bend) extend actual
suffix row words at each source residue. The model keeps an all-zero
layout outside the started bins until a legal row starts it or the
final readout selects residue zero. Projecting the lists to their lengths
commutes with the scalar production update, including unused bins.
The complete initialized scan then returns the physical list length at
the selected residue. Run `make verify-free-history` for the induction.
The [live untracked count laws](Proofs/CodecRowSweepNativeFreeLaws.bend)
connect the actual untracked dispatch to that length at every typed live
prefix. The scalar case supplies its own arithmetic. A generic coefficient
type requires exact addition, scaling and lifting. Run
`make verify-row-sweep-native-free` for the composed check.
The [unrestricted occurrence laws](Proofs/CodecFreeHistoryCopiesLaws.bend)
show that the row enumerator extends a wanted predecessor once exactly
when the chosen physical row passes. The destination combines the
source occurrences using its actual geometry and residue test. A
predecessor with a known residue contributes from just that source lane.
Restoring the leading history adds one copy only for the zero layout
in lane zero. Run `make verify-free-history-copies` for these laws.
The [unrestricted replay laws](Proofs/CodecFreeReplayLaws.bend) apply
the occurrence recurrence across all rows. Each wanted layout follows
one path with a rejected, leading-empty, or started status. The two
live statuses are disjoint. The initialized scan contains that layout
exactly once when replay accepts it at the requested residue and
zero times otherwise. Run `make verify-free-replay` for the induction.
The [unrestricted geometry laws](Proofs/CodecFreeGeometryLaws.bend)
split the physical row gate into a nonempty row and a leading zero
row. A live single-path step has the same acceptance when its leading
status agrees with occupancy above the row. Run
`make verify-free-geometry` for this step comparison.
The [whole-board laws](Proofs/CodecFreeBoardLaws.bend) propagate the phase
invariant through aligned physical masks. They identify acceptance with
the catalog geometry and fixed-cell predicates. The [residue laws](Proofs/CodecFreeBoardResidueLaws.bend)
derive the remainder of the actual pending-cell count and compose it
with that acceptance. Run `make verify-free-board` for the composition.
The [untracked catalog occurrence law](Proofs/CodecFreeCatalogLaws.bend)
discharges alignment with the saved prefix's native masks. It equates
the replay vote with the original catalog leaf by applying the actual
hole cutoff to a restoration of the fixed top slice. Each such layout
occurs exactly once if the original leaf accepts its unread suffix and
zero times otherwise. Run `make verify-free-catalog` for this proof.
The [unrestricted history support law](Proofs/CodecFreeSupportLaws.bend)
checks exact layout depth and agreement with the fixed first-column
cells. Each row attachment preserves these facts, and the leading-empty
candidate carries the same invariant before it is restored to bin zero.
Run `make verify-free-support` for the complete scan and readout.
The [encoding laws](Proofs/CodecFreeEncodedLaws.bend) transport row
multiplicity to packed board words and use the actual live prefix to
identify the fixed top word. Stripping that word preserves the full
history count. Run `make verify-free-encoded` to check both transport laws.
The [untracked count laws](Proofs/CodecFreeCountLaws.bend) fold the exact
suffix occurrences into the original catalog subtree count. The native
count agrees with that subtree whenever its actual dispatch disables
hole tracking, for every valid typed nonempty live prefix. The scalar
specialization discharges its arithmetic. The general theorem takes
exact addition, free scaling and lifting as premises. Run
`make verify-free-count` for the composition.
The [unrestricted closure law](Proofs/CodecFreeNormalLaws.bend)
carries a per-value predicate through each actual residue lane, the
leading-empty contribution and final selection. It takes a separate
admissibility predicate for row weights, so the digit proof can use the
existing catalog coefficient bound.
The [wide normalization law](Proofs/CodecFreeDigitNormalLaws.bend)
discharges those premises using the production digit add, scale, zero
and one at catalog width. The proof passes the radix and coefficient
ceiling through as data with equality witnesses to their configured
values. This keeps the arithmetic symbolic during checking. It
proves normalized digits at the selected output with an existential
limb bound. The public maximum limb count is a separate obligation.
The [live digit law](Proofs/CodecFreeNativeDigitsLaws.bend) applies
this invariant to the executable wide count call at a typed live
prefix. It uses the checked splitter and dispatch equation, and the
key's column limit bounds the actual untouched suffix width.
Run `make verify-free-native-digits` for this transport.
The [native value laws](Proofs/CodecFreeDigitValueLaws.bend) discharge
unrestricted arithmetic with exact production addition, scaling and the
zero and one seeds. The [live value composition](Proofs/CodecFreeNativeValueLaws.bend)
uses the same dispatch equation on the wide and scalar calls. The scalar
catalog correspondence then gives the exact value of the wide count at
every valid typed live prefix that skips holes. Run
`make verify-free-native-value` for the composition.

The [canonical weight laws](Proofs/CodecFreeNativeWeightLaws.bend)
use the binary suffix bound and the checked radix capacity to give
an exact weight within eleven limbs whenever at most 291 bits remain.
If 48 or more bits remain, the public count selects that kernel.
From 5 through 47 bits, the public count lifts the scalar result
at the configured radix. The [scalar-lift laws](Proofs/CodecScalarLiftLaws.bend)
prove its value and normalization when the count is below the
radix squared. The suffix bound discharges that premise. The
dispatcher carries the radix as an argument, and the proof refers
to the same fixed specialization used by the public wrapper. For
typed live prefixes the scalar law covers both decisions of the
hole-tracking test, using the proved allocation on the tracked
route. The combined untracked law covers the short shortcut and both
arithmetic branches at typed live prefixes through 291 unread bits.
The [short count law](Proofs/CodecCatalogShortLaws.bend) separately covers
every fitting chronological prefix with at most four unread bits, including
terminal and rejected cursors. It connects the residual mass to the same
catalog subtree without requiring a hole tracking condition. A second law
gives the exact canonical zero weight at every fitting rejected prefix,
regardless of its suffix length. Run
`make verify-free-native-weight` for the combined public law.
The [prefix decomposition](Proofs/CodecPrefixFrameLaws.bend) derives the
completed columns, open column and unread width from the chronological
bit list. The [public prefix law](Proofs/CodecPublicPrefixLaws.bend) uses
that decomposition to check every fitting prefix with at most 47
unread bits, including terminal and rejected prefixes. Run
`make verify-public-prefix-count` for this composition.

The [native suffix laws](Proofs/CodecPublicPrefixReadyLaws.bend) carry
the full public weights to every child reached by the native walk. On
every fitting suffix, native rank has the same accepted words and numeric
IDs as the original catalog, and native select returns the same result
for each canonical index. The walk passes the radix as an argument shared by the
counter and digit arithmetic. This keeps the proof symbolic until it
uses the configured radix. The same check proves both round trips. For
a successful rank, the subtree capacity bounds the returned digits so
selection can consume them directly. For a successful selection, digit
normalization and uniqueness recover the exact original canonical ID.
Run `make verify-public-prefix-ready`.

The [catalog digit bound](Proofs/CodecCatalogDigitBudgetLaws.bend) uses
the largest supported shape, 14×28. A fitting prefix has at most 392
unread bits, so its structural count is at most `2^392`.
The factored radix is at least `2^36`, which leaves room for any
such count in eleven digits. The law takes exactness and normalization
as premises. Run `make verify-catalog-digit-budget` for the standalone
extended check.

The [unrestricted public prefix law](Proofs/CodecPublicUntrackedLaws.bend)
combines the full digit bound with the executable wide counter's exactness
and normalization. For a fitting raw prefix whose reached cursor skips
hole tracking, it checks the exact canonical weight returned by the public
counter at any catalog width. It also covers terminal and rejected prefixes.
Run `make verify-public-untracked` for this composition.

The [tracked normalization law](Proofs/CodecTrackedNativeDigitsLaws.bend)
covers the executable wide count when its live dispatcher tracks holes.
It checks the zero and one seeds, both grouped placement loops, every
array update and the final residue tally. The tracked scan uses the
same multiplier as the unrestricted scan. Each tracked factor is at
most 1,716, so the multiplier takes its direct path. Run
`make verify-tracked-native-digits`.

The [tracked value law](Proofs/CodecTrackedNativeValueLaws.bend) checks
that these digits represent the exact catalog subtree size at each valid
typed live tracked prefix. It uses the same numerical row recurrence
and physical occurrence proof as the scalar route. Passing the radix
as proof data allows the checked production addition and scaling to
instantiate the same recurrence. Run `make verify-tracked-native-value`.
The [tracked weight law](Proofs/CodecTrackedNativeWeightLaws.bend) also
proves that each exact result fits the eleven-digit limit at all supported
catalog dimensions. Run `make verify-tracked-native-weight`.

The [full public weight law](Proofs/CodecPublicWeightsLaws.bend) checks
the original catalog weight at every fitting chronological prefix,
including rejected states, the short shortcut, both scalar routes and
both wide routes. The wide proof shares one prefix decomposition
with the guarded unrestricted result. Run `make verify-public-weights`.

Rank and select traverse cells in column-major, top-first order.
A nonempty query splits the length after the current cell into full
untouched columns and the cells that follow it in its own column.
The sweep and factor counter use the quotient as the suffix width
and one plus the remainder as the open height. The residual update
closes the column on a zero remainder. The
[geometry laws](Proofs/CodecPrefixChargeLaws.bend) check both results
for any positive height and in-range offset. They also show that
every remaining length splits into an in-range offset and a whole
column count that reconstruct the length. This is the same quotient
and remainder relationship used to unpack the digits of a wide ID.
For a positive split length, decreasing the offset by one has the
same result as dividing the shorter length again. At offset zero,
the same law decreases the whole-column count and sets the offset
to one less than the column height. The factor-order residue proof
uses the second coordinate of this identity.

Each of two rolling layers has `2 × (suffix + 1) × (cap + 1) × modulus`
logical counts, rounded up to a power of two. The factor of two
tracks whether the first unfinished column has started. The
largest possible logical layer bound using the separate catalog
limits is 44,016 counts. If the restored cap already permits
`(suffix + 1) × (rows − 1)` holes, every column fits the budget.
The prepared plan stores the initial cursor and capacity.
Each in-range natural table index decodes by successively dividing
by the residue modulus, the number of hole levels, and two.
The [row-sweep bounds law](Proofs/CodecRowSweepLaws.bend) checks
that the active count, hole count, and residue recovered this way
each fit their coordinates. The forward pack uses the same
quotient-and-remainder layout. Packing bounded coordinates fits
inside the table, and decoding this natural slot recovers all four
fields. Repacking a decoded index also recovers the index, so the
logical slots and bounded row states are in bijection. The native address uses that slot as its input to
`U32.from_nat`. The address law proves conversion preserves the
natural slot whenever it fits in 32 bits. For the tracked branch,
the height, suffix, modulus, and hole cutoff imply a sixteen-bit
table range. The composed address law shows that bounded states
in that branch preserve their slot through the native conversion.
The [final lane laws](Proofs/CodecRowSweepLaws.bend) recover the
ordinal and residue from each index in the tally and show that the
stride visits every in-range slot of the requested residue once.

The [unrestricted transfer](Tetris/CodecFreeRows.bend) applies when
the restored cap is at least that bound, or when the residual balance
covers all holes that the unread cells can still spend. Each untouched
column contributes at most `rows − 1` to the latter bound. A started
first column can spend one hole for each unread cell. An unstarted
first column must reserve a cell for its top, so its bound is one
less, with saturation at zero. Row choices then depend on the
fixed bits and the completed-column masks. The binomial weights
form a polynomial indexed by occupied-cell residue.
Its cyclic product advances the four or fewer counts of histories
that have an occupied row. One Boolean records the all-empty
history, which can start an occupied row or remain empty if the
current row permits it. Each row creates its coefficients from
the unfinished suffix width. This path uses no count arrays.
The transfer scales each count once. For a wide count, factors up to 2,048 use direct
limb multiplication. Larger factors split each 37-bit limb into
24-bit and 13-bit parts and pass the carry between them within
the base-`2^37` digit format.

The [unrestricted row laws](Proofs/CodecFreeRowsLaws.bend) check
the Pascal weight loop, the partition into eligible empty and
nonempty rows, all four cyclic output lanes modulo four, and the all-empty
contribution to the final count.
The [binomial total law](Proofs/CodecBinomialLaws.bend) proves that
the full row of weights sums to `2^n` for `n` free cells. A partial
sum over the remainder of a Pascal row obeys the same addition
rule as an individual coefficient.
Each iteration can deposit its coefficient at most twice, for
the empty and filled choices in the first unfinished column.
The unrestricted row laws connect that budget to the executable
loop and bound each returned weight by `2^14` at widths up to 14.
The [catalog suffix law](Proofs/CodecPrefixChargeLaws.bend)
supplies the width condition for an in-range count. A nonempty
suffix has a current cell, leaving at most thirteen complete
columns after its column.

The [hole-bound laws](Proofs/CodecHoleBoundLaws.bend) check the
cutoff against the catalog's actual mask builder and hole
measurement. A packed column within `rows` contributes at most
`rows − 1` holes, with saturation at zero for empty geometry.
At that bound summed over the unfinished columns, every measured
completion fits. Subtracting the packed prefix charge from the
completed charge fits the original budget exactly when the
completed charge fits the restored budget used by the sweep.
The catalog's entire counted reference tree is equal with a
saturated cap or with its cap erased. This equality covers every
prefix count and ID in the reference.
The [streaming charge laws](Proofs/CodecPrefixChargeLaws.bend) prove
that a top-first prefix which fits in the packed word incurs
exactly the measured charge from that word. The factor builder
uses the structural population count in that measure. The
residual transition pays the same zero-or-one debit with its
actual packed budget, or rejects if the debit exceeds the budget.
For an unfinished column, the paid debit and the new packed
charge cancel in the restored budget. Closing the column starts
the next column with the paid balance. The transition folds
the finished word into the intersection and union and sets the
current word to zero. The same laws prove the unread-cell bound for
every continuation, give tails that attain the first-column bound, and show that
disabling tracking at the cutoff covers the combined hole charge
of the first-column continuation and the untouched columns.
The [column-portion law](Proofs/CodecResidualColumnsLaws.bend)
checks a fitting top-first slice against the native restriction.
At any live endpoint, an unfinished column retains its packed bits
and the previous masks. Completing the column folds its packed bits
into the intersection and union and starts the next column empty.
The same entry splits the actual bit-list input into complete columns
and a final partial word. Its [catalog-prefix law](Proofs/CodecResidualColumnsLaws.bend)
proves that every live cursor has exactly the corresponding row
intersection, row union and partial word. If the list extends beyond
the board, the model stops at its final cell. The [budget law](Proofs/CodecResidualBudgetLaws.bend)
sums the reference hole debits for those same columns. It checks both
the exact remaining allowance and rejection when the debit exceeds it.
The [occupancy law](Proofs/CodecResidualResidueLaws.bend) checks the
count of consumed filled bits modulo the key's cell modulus on every
live cursor. The same entry combines all three observations into
the exact residual acceptance decision. The [column laws](Proofs/CodecResidualColumnsLaws.bend)
also identify top-first packing with the catalog's bottom-first mask
and recover the completed mask fold from a flat sequence of columns.
The [catalog layout laws](Proofs/CodecResidualCatalogLaws.bend)
split any full-width word into the correct number of complete columns,
recover the original bits by flattening, and reproduce the catalog's
statistics by folding those columns in input order.
The [natural admission law](Proofs/CodecResidualNaturalLaws.bend) proves
that these same catalog keys use the natural hole-cap and residue tests
in the streaming decision. The native initial budget fits in nine
bits after clipping, and the clipped cap and requested cap accept the
same hole totals.
The row-transfer proof still has to connect these fields to the count
of completions.

Wide counts use only the necessary base-`2^37` digits. Eleven digits
can hold the `2^392` assignment bound. The grouped transfer multiplies
one binomial factor at a time, bounded by `C(13, 6) = 1,716`.
The [binomial laws](Proofs/CodecBinomialLaws.bend) prove this
is the exact maximum for any group of at most thirteen untouched
cells. They lift smaller groups to the widest Pascal row using
monotonicity in the number of spare cells.
The [grouped walk laws](Proofs/CodecRowSweepLaws.bend) show that a
walk seeded with one advances through exact Pascal coefficients
for both groups of untouched columns and stays within that bound.
A normalized limb multiplied by such a factor, plus its carry,
fits in a 48-bit word. The [digit laws](Proofs/CodecDigitsLaws.bend)
check the numerical values of addition, scaling, and scalar lifting
at any positive radix. They also prove that multiplying a digit in
two parts returns exactly the carry and remainder of direct division
at the product of the two bases. An induction then shows that choosing
either multiplication path yields the exact same digit sequence.
The bounded product law checks both multiplication stages and
keeps the outgoing carry below the factor. For a normalized limb
and a catalog weight at most `2^14`, its bounds put the partial
products below `2^38` and `2^27`, respectively. The native probe
checks both maximal and alternating digit patterns at every factor
through `2^14`. The remaining arithmetic bridge connects every
reachable grouped loop call to the checked walk and relates the
arithmetic to native word operations.
The [subtraction laws](Proofs/CodecDigitSubtractLaws.bend) check
exact value and canonical output at any positive radix, given
canonical inputs with enough value for the operand and one borrow.
Universally connecting the codec's query operands to these premises
and establishing board-language correspondence remain open.
The [packed and wide order laws](Proofs/CodecDigitsLaws.bend)
formalize how disjoint consecutive ID intervals compare. A
bounded low digit cannot reverse the order of distinct high
parts. Induction applies that fact to complete wide values
accepted by the validity check.

### Memoized structural compiler

`CodecMemo.build(key)` builds a counted root for the streaming structural
language. It reads cells in the existing column-major, top-first order.
The state holds the completed columns' row intersection and union, the
current column, the remaining hole budget, and the cell-count residue.
Column boundaries follow from the cell position. A zero after the first one
in a column consumes a hole. Exceeding the budget enters a rejecting state
without exploring further assignments along that prefix. A rejecting
branch shares the cached shorter rejecting suffix. The modulus is
1, 2, or 4 according to the key's width.

The builder creates a map for each remaining word length and reuses a
matching state's compiled table. Each entry contains an equality proof
to the scalar reference for its exact state. A cache hit checks the state
even when the index matches. At heights up to six the index uses one
packed word, and at greater heights it uses the five field values. On
supported small shapes the five fields fit disjoint bit ranges. The
exact comparison protects the result even if a cache entry was indexed
under a different key. A fixture exercises that case.

The [memo laws](Proofs/CodecResidualLaws.bend) establish prefix
composition, equality to the scalar reference, exact acceptance and
subtree counts, and both inverse laws. Whole-language comparisons
against the original structural builder cover 2×2 with zero holes,
2×3 and 3×2 with one hole, and 4×2 with two holes. These cover all three
moduli. Agreement on every leaf determines the same dense IDs on those
fixtures. The general bridge to the original structural predicate is
open. Rust's additional exclusions are outside this streaming rule.

Run `make codec-memo` to build the 10×4 structural roots for one and two
holes. The native probe checks 58,623,895 and 396,487,310 IDs,
respectively, round-trips the first, middle, and last IDs, and rejects
the first out-of-range ID. This runs the builder once per root. The
compiled program has no call to the scalar reference builder. A native
probe for larger shapes needs resource and count-width bounds. A compact
serialized DAG is still needed to retain sharing across staged builds.

### Count-only structural codec

`CodecMass.build(key)` compiles suffix counts for the streaming
structural rule, including positive hole budgets and every catalog
occupancy modulus. Use `size(key, codec)`, `encode(key, codec, word)`
and `decode(key, codec, id)` with the same full key. A build visits
residual states indexed by remaining word length and reuses their
counts. It retains the maps and omits decision nodes and child links.
Terminal and rejected states are computed directly.

Each stored count carries an equality to its saved state's scalar
count. Lookup compares all five live-state fields before reusing a
value. A miss or mismatched entry recomputes the needed count using
the lower memo levels. Both builders use the same Boolean state
comparison. The proof that it implies state equality is used only
in a rewrite and is erased from native code. The query reads the
map without reconstructing its lookup path.

The [count-only laws](Proofs/CodecMassLaws.bend) establish exact
count, rank and select agreement with the scalar residual tree for
every well-typed memo. The public capacity, encoder and decoder
laws specialize those agreements to the compiled key. They
preserve the same dense IDs and rejection behavior as the
memoized graph for the streaming language.

Use `make codec-mass` for the native 10×4 probes and explicit ID
comparisons. This builder uses native `Nat` and currently expects
the caller to choose a key whose exact counts fit in 48 bits.
The API uses the same catalog key as the modular zero-hole codec.
A unified guarded builder and a packed count snapshot remain open.

### Packed structural query image

`CodecPacked.build(key)` builds an in-memory query image from the
count-only residual memo. `CodecPacked.pack(key, codec)` accepts an
already built count-only codec. Projection proceeds from shorter to
longer suffixes. It checks each child's complete residual state, the
sum of both child counts, and that both addresses precede the new
record. The temporary maps are released after projection.

Address zero rejects at any depth. Address one accepts the empty
suffix. Every positive-count internal state uses two native words.
The first holds its zero child's count. The second holds two 24-bit
addresses. A rank accumulates the zero-child count when it follows
a one. Select uses the same count to choose an address and adjust the
local ID. The native array rounds its slot capacity up to a power
of two.

Call `encode(key, codec, word)` and `decode(key, codec, id)` with the
same key. Each call returns the codec alongside the result because
the native array has linear ownership in Bend. Queries traverse the
packed records directly. The [packed laws](Proofs/CodecPackedLaws.bend)
check exact link encoding, the packed word bound, and preservation
of both kinds of query step with explicit links. The universal
construction and whole-query correspondence laws remain open.
Use `make codec-packed` to compare sampled IDs with the memoized
graph and probe rejection and the maximal packed word.

The packing guard enforces the 24-bit address space. Build input
must also satisfy the native count width for the residual compiler.
The in-memory loader below validates reusable row snapshots. A file
representation remains open.

### Checked snapshot loading

`CodecPackedSnapshot.freeze(key, codec)` produces a version-one Bend
value containing the full key, root address, claimed count and populated
rows. Sentinel addresses and array padding are implicit. To reuse that
value, call `load(key, snapshot, max_records, max_visits)`. Loading checks
the full key, schema, record budget and row count before replay. It
rebuilds the array from the rows. The successful result owns the array
for `CodecImageCheck.codec(key, verified)` and the packed query API.

`CodecImageCheck.verify(key, codec, max_visits)` handles an existing
array directly. It starts from the rule's initial residual state and
checks both branches from each reached state and address. The checker
memoizes by remaining depth and residual state, and checks the address
again on a hit. It recomputes leaf acceptance, verifies earlier child
links, checks the recorded zero-child count and compares the computed
root count to the header. A live state at address zero must replay to
zero accepted suffixes. Each uncached internal read or synthetic
address-zero read consumes a visit credit. Extra slots outside the
reachable image are outside replay coverage.

The [capacity law](Proofs/CodecImageCheckLaws.bend) proves the count in
every verified result equals the scalar residual tree's count. Replay
checks the branch data operationally. Universal equivalence from a
successful loaded image to every packed encode and decode result
remains open. `make codec-image` exercises direct replay, freeze and
load, and sample ID equality against the memoized graph.

### Optimizing the codec

The [optimization laws](Proofs/CodecOptimizationLaws.bend) fix three
contracts. A fixed-order full tree is determined by its acceptance leaves
and exact counts. A prefix cache preserves the rank and the decoded word
on its local interval. Restoring omitted equal-child decisions doubles
completion count at each level and preserves the weighted prefix offsets.
The dense capacity laws also make the ID width exact. For `b` bits use
capacity `2^b`. If it is smaller than the count, selecting that capacity
gives an admitted board whose unchanged ID cannot fit.

The next implementation passes have distinct targets.

1. **Build from rule states.** The zero-hole compiler uses this argument on ten columns. Each
   column is completely described by its height. The rows have no gaps,
   a full row exists exactly when every column is nonempty, and the sum
   of heights must be even. The count-only implementation uses the
   remaining columns, the required parity, and whether an empty column
   is still required. Heights in ascending order have the current
   top-first, zero-before-one cell order.

   The streaming compiler already memoizes those residual rule states
   for positive hole budgets. A next step is to intern equivalent
   suffixes whose raw states differ, and release construction maps after
   storing a flat graph.
2. **Reduce and share.** Intern exact `(level, zero child, one child)`
   triples, remove equal-child decisions using the skip weights, and
   retain one root per key. Once the reduced graph is implemented, prove
   equivalence to the reference's fixed-order language and counts. For
   ordinary ordered Boolean decision diagrams, the reduced graph has
   the minimum node count at the fixed order. That is the target graph
   theorem. Packed bytes and query costs also depend on the record format.
   [Bryant's reduction and minimality theorem](https://www.cs.tufts.edu/comp/150FP/archive/randall-bryant/bdds.pdf#page=5)
3. **Pack and specialize.** Measure index and count widths, then check
   packing round trips and overflow bounds. Use packed columns for I/O,
   and try prefix tables only after they agree with scalar rank/select.
   Vary jump length and layout independently. The same logical ranks
   must survive every change in the query representation.

Use the small fixture keys for complete comparisons. Advance through
standard-width height two, then four, using zero, one, and two holes where
supported. Compare only builders with the same admission language and
ID order. Record generation wall time, CPU time and peak memory,
retained bytes and node counts, then warmed encode and decode throughput
separately. Keep a rejected configuration or out-of-range rank in the
controls. Retain the exhaustive builder as the oracle on domains where
it fits. The modular codec gives a compact zero-hole profile. The count-only
positive-hole profile reduces build memory. The packed query image trades
a projection pass for faster queries than the residual count map. Interchange
and verification of serialized images remain open.

## Proofs

Game and certificate definitions live in `Tetris/`, reusable proofs in
`Proofs/`, and finite witnesses in `Examples/`. Law statements and proof
bodies are grouped into independently checked entries so each fits the
existing CPU budget.

| Subject | Laws | Check entry |
| --- | --- | --- |
| Engine and reflection | [LAWS](LAWS.bend) | [PROOF](PROOF.bend) |
| Online policies, return certificates, bounds and inverse transitions | [StrategyLaws](Proofs/StrategyLaws.bend) | [StrategyVerification](Proofs/StrategyVerification.bend) |
| Bounded low-band renewal experiment | [ReturnSearchLaws](Proofs/ReturnSearchLaws.bend) | [ReturnSearchVerification](Proofs/ReturnSearchVerification.bend) |
| Value functions and safety | [ValueLaws](Proofs/ValueLaws.bend) | [Value](Proofs/Value.bend) |
| Raw-bit linear policy | [LinearLaws](Proofs/LinearLaws.bend) | [Linear](Proofs/Linear.bend) |
| Markov state and positional safety | [MarkovLaws](Proofs/MarkovLaws.bend) | [Markov](Proofs/Markov.bend) |
| Tetris as a controlled process | [ProcessLaws](Proofs/ProcessLaws.bend) | [Process](Proofs/Process.bend) |
| Choice across horizons | [ChoiceLaws](Proofs/ChoiceLaws.bend) | [Choice](Proofs/Choice.bend) |
| Dense board codec, snapshots and optimization | [BoardCodecLaws](Proofs/BoardCodecLaws.bend), [CodecCatalogLaws](Proofs/CodecCatalogLaws.bend), [CodecOptimizationLaws](Proofs/CodecOptimizationLaws.bend) | [CodecCatalog](Proofs/CodecCatalog.bend) |
| Shared hole-free codec | [CodecHoleFreeLaws](Proofs/CodecHoleFreeLaws.bend) | [CodecHoleFree](Proofs/CodecHoleFree.bend) |
| Count-driven rank and select | [CodecCountingLaws](Proofs/CodecCountingLaws.bend) | [CodecArithmetic](Proofs/CodecArithmetic.bend) |
| Arithmetic zero-hole counts | [CodecArithmeticLaws](Proofs/CodecArithmeticLaws.bend) | [CodecArithmetic](Proofs/CodecArithmetic.bend) |
| Modular zero-hole codec | [CodecModularLaws](Proofs/CodecModularLaws.bend) | [CodecModular](Proofs/CodecModular.bend) |
| Count-only structural codec | [CodecMassLaws](Proofs/CodecMassLaws.bend) | [CodecMass](Proofs/CodecMass.bend) |
| Prepared cache coverage and queries | [CodecCacheDomainLaws](Proofs/CodecCacheDomainLaws.bend) | [CodecCacheDomain](Proofs/CodecCacheDomain.bend) |
| Factored cap restriction | [CodecCapLaws](Proofs/CodecCapLaws.bend) | [CodecCap](Proofs/CodecCap.bend) |
| Isolated cap hole counts | [CodecCapGapLaws](Proofs/CodecCapGapLaws.bend) | [CodecCapGap](Proofs/CodecCapGap.bend) |
| Codec reachability exclusions | [CodecReachabilityLaws](Proofs/CodecReachabilityLaws.bend) | [CodecReachability](Proofs/CodecReachability.bend) |
| Streaming prefix charges | [CodecPrefixChargeLaws](Proofs/CodecPrefixChargeLaws.bend) | [CodecPrefixCharge](Proofs/CodecPrefixCharge.bend) |
| Codec hole bounds and cap erasure | [CodecHoleBoundLaws](Proofs/CodecHoleBoundLaws.bend) | [CodecHoleBound](Proofs/CodecHoleBound.bend) |
| Unrestricted row counting | [CodecFreeRowsLaws](Proofs/CodecFreeRowsLaws.bend) | [CodecFreeRows](Proofs/CodecFreeRows.bend) |
| Multi-digit codec arithmetic | [CodecDigitsLaws](Proofs/CodecDigitsLaws.bend) | [CodecDigits](Proofs/CodecDigits.bend) |
| Wide digit subtraction and borrow | [CodecDigitSubtractLaws](Proofs/CodecDigitSubtractLaws.bend) | [CodecDigitSubtract](Proofs/CodecDigitSubtract.bend) |
| Grouped row-sweep counts | [CodecRowSweepLaws](Proofs/CodecRowSweepLaws.bend) | [CodecRowSweep](Proofs/CodecRowSweep.bend) |
| Binomial weights for free column cells | [CodecBinomialLaws](Proofs/CodecBinomialLaws.bend) | [CodecBinomial](Proofs/CodecBinomial.bend) |
| Column factor order | [CodecFactorOrderLaws](Proofs/CodecFactorOrderLaws.bend) | [CodecFactorOrder](Proofs/CodecFactorOrder.bend) |
| Cumulative column convolution | [CodecConvolutionLaws](Proofs/CodecConvolutionLaws.bend) | [CodecConvolution](Proofs/CodecConvolution.bend) |
| Factored row exclusion | [CodecFactoredLaws](Proofs/CodecFactoredLaws.bend) | [CodecFactored](Proofs/CodecFactored.bend) |
| Wide zero-hole counts and construction | [CodecWideLaws](Proofs/CodecWideLaws.bend) | [CodecWide](Proofs/CodecWide.bend) |
| Checked packed image loading | [CodecImageCheckLaws](Proofs/CodecImageCheckLaws.bend) | [CodecImageCheck](Proofs/CodecImageCheck.bend) |
| Packed structural query image | [CodecPackedLaws](Proofs/CodecPackedLaws.bend) | [CodecPacked](Proofs/CodecPacked.bend) |
| Memoized structural codec | [CodecResidualLaws](Proofs/CodecResidualLaws.bend) | [CodecResidual](Proofs/CodecResidual.bend) |
| Finite examples | | [ALL](Examples/ALL.bend) |

Run `make proof-index` to list public laws by subject with both source
locations. Search by law name, subject or guarantee, for example
`make proof-index QUERY="controllable predecessor"`. For the underlying proofs,
follow the call at the indexed proof location. To find internal definitions,
run `rg -n 'def prefix' Proofs/ Tetris/`. The index is generated from the
declarations and reports an unmatched law or proof as an error.

| Question | Start here |
| --- | --- |
| What is the underlying mathematical process? | [Process](Tetris/Process.bend), laws 18 and the section above |
| How do finite choice obligations lead to the infinite game? | [Finite horizons and their limit](#finite-horizons-and-their-limit), laws 19 |
| What exactly does the engine do? | [Game](Tetris/Game.bend), [State](Tetris/State.bend), [Placement](Tetris/Placement.bend), laws 01–06 |
| How do we transfer between reflected states? | [Reflection](Tetris/Reflection.bend), [ReflectionPolicy](Tetris/ReflectionPolicy.bend), laws 07–08 |
| Why can a safety strategy ignore its history? | [Markov](Proofs/Markov.bend), [Predecessor](Tetris/Predecessor.bend), laws 17 |
| What certifies online safety or entry? | [Policy](Tetris/Policy.bend), [Predecessor](Tetris/Predecessor.bend), [PolicyEntry](Tetris/PolicyEntry.bend), laws 08–09 |
| How does a value threshold certify safety? | [Value](Tetris/Value.bend), [ValueLaws](Proofs/ValueLaws.bend), laws 15 |
| How do raw-bit scores choose a move? | [Linear](Tetris/Linear.bend), [LinearLaws](Proofs/LinearLaws.bend), laws 16 |
| How do bounded returns compose? | [Return](Tetris/Return.bend), [ReturnBank](Tetris/ReturnBank.bend), laws 09 and 14 |
| What necessary conditions prune a state? | [Potential](Tetris/Potential.bend), [FiveBag](Tetris/FiveBag.bend), [RegionalBudget](Proofs/RegionalBudget.bend), laws 10 and 13 |
| How do we specialize a board codec? | [Board codec snapshots](#board-codec-snapshots), laws 20–31 |
| How do we reconstruct and encode predecessors? | [InverseState](Tetris/InverseState.bend), [InversePartition](Tetris/InversePartition.bend), laws 11–12 |

An import can be essential coverage even when it has no qualified call.
Inspect the check entries’ import closure when adding a pure Bend source.

## Toolchain and checks

[toolchain.env](toolchain.env) pins Bend2 and Bun. `scripts/bend` launches the
pinned external compiler using Bun; `scripts/check.sh` enforces 20 CPU and 60
wall seconds for each proof entry and requires `ALL PROOFS CHECK`. Run `make
check` for all entries or `make test` to add proof-index checks, archive
transport tests and Bend negative controls.
`make verdict` is the optional independent kernel gate and needs its separate
backend. The small controls do not replace the removed mutation and runtime
integration suites. A missing verdict, cap hit or parser error is unresolved.

## First-loss coefficients for a fixed policy

The numerator for turn `n` counts legal input prefixes on which the policy
first fails at exactly that turn. Dividing by the number of legal length-`n`
prefixes gives the Taylor coefficient under uniformly shuffled bags. Every
legal finite prefix has positive probability, so a single losing stream
would contribute a positive coefficient at its first failure.

The [first-loss series](Proofs/FirstLossSeries.bend) connects zero counts at
every turn with safety on every legal prefix in both directions.

For an order-`d` piece recurrence, compare the first `d + 1` coefficients
at a common horizon. A word first failing on turn `j` gets one copy for
every legal suffix of length `d + 1 - j`. The numerator and denominator
both gain that suffix factor, including at a refill. The formal law is
`first_loss_taylor_normalization`.

To use `first_loss_taylor_recurrence`, supply the same two lists of natural
weights (functions on lags `0..d`) everywhere, a domain preserved by
successful moves, and one equality at offset zero on every state in that
domain. Lag zero is the newest coefficient. Moving negative weights to the
other side and clearing a positive denominator represents any signed
rational recurrence. The theorem reuses that equality on the live
successors of each reveal and derives every later equality. With a nonzero
leading coefficient, domain membership for the empty board and the first
`d` zero numerators there, `first_loss_taylor_survives` gives safety against
every legal sequence. The two-piece O/I example shows the limit of fitting
at a single board. Its first-loss probabilities are 1/2, 1/2, then 0.

A finite partition supplies these identities from one-piece data. Give each
in-domain live state a label below `r`. Fix one positive denominator `L`
across all classes. For every reachable state, the one-piece loss probability
must equal `loss[label] / L`. For each destination class `j`, the probability
of playing successfully into it must equal `row[label,j] / L`. Both tests
divide by **all** legal reveals, including ones where the policy fails. Unused
destination indices can be filled with zero. The domain must contain every
successful successor of its members.

In [FirstLossClasses.bend](Proofs/FirstLossClasses.bend),
`first_loss_class_coefficient` proves that the integer vector starting at
`loss` and updated by `row` gives the original game's first-loss fraction
at offset `n` after division by `L^(n+1)`. `first_loss_same_class` compares
the game fractions directly by cross multiplication. The
[Lean companion](Algebra/FirstLossClasses.lean) derives the same aggregation
from finite successful draw slots. The characteristic polynomial of the
rational matrix `row / L` gives fixed recurrence weights of order at most
`r` simultaneously for every class. The corollary `zero_from_class_count`
makes the resulting finite safety test explicit: check the first `r` terms
at the initial state once the partition is certified. This is a matrix on classes. The proof
requires no enumeration of the concrete boards. Lean and Bend are checked
separately; the shared mathematical interface is the integer class recurrence.
Bend's current template checker accepts the generic body but rejects a
fully specialized invocation that captures a runtime state. The concrete
collision and a two-class policy with exact probabilities 0, 1, 0, 0, ...
are checked directly, including each of its seven legal first draws.

With the two-class control, every first draw is placed at the left wall.
On each subsequent legal reveal the policy selects the first column outside
the board. The two class vectors therefore give first-loss probabilities
0, 1, then zero forever; the shortest recurrence from the first term has
order two. This losing example exercises an actual survival transition.

Run `make verify-first-loss-classes` here. The Lean check uses the sibling
`tetris-atlas-proofs/proofs` Lake environment with Lean and mathlib v4.29.1.
Set `LEAN_PROOF_DIR` to a different checkout of that environment if needed.
The [wall-drop example](Examples/FirstLossClasses.bend) starts at the empty
board. Both `O,J` and `J,O` reach (mask 62, height 4). The next reveal
reaches (mask 54, height 5) on one of five draws in the first case and on
zero of five in the second. Two longer replay certificates reach mask 30
and height 19 after ten draws. One loses on one of its four next pieces
and the other loses on three. Even the first Taylor coefficient cannot be
read from that key alone under this policy.

### A five-bag cycle for column counts

After the established three-bag opening, `fourth` and `fifth` select a
placement for each visible piece from the previously chosen second-bag
layout. Every order gives a total of 11 or 12 deliveries per column after
bag four and 14 per column after bag five. `cycle_ledger` transfers this
identity to the physical afterboards by accounting for every clear.
`cycles_ledger` gives the same equality after any number of repetitions.
These hard-drop afterboards are defined even on a path that has already
lost. For example, repeating O,I,S,Z,T,L,J gives first loss at draw 33
under these placements. Lean checks every landing, clear and earlier live
board. At draw 32 the remaining T,L,J must deliver
`[2,1,1,1,1,2,0,0,1,3]` to finish with equal populations. The two
rightmost columns can accept exactly one piece. Only the T can go there
while leaving a realizable quota for the other two pieces. That T tops
out. A different T keeps both possible orders of L and J live through
refill. Run `make verify-first-loss-opening-cycle` to check the proofs.
[Forced T and safe alternative](Algebra/FirstLossOpeningConflict.lean) ·
[Layouts and physical count proof](Algebra/FirstLossOpeningCycle.lean)

### Recurrence of the actual bag-loss series

Use `make verify-first-loss-boundary-order` in this directory.
`coefficient_eq_iterate` identifies the piece Taylor coefficient with
the expected next-draw hazard after the preceding successful draws.
`bag_order` supplies recurrence weights for the actual whole-bag masses
of any valid stationary solver. If exactly D live boards can occur at a
refill, D weights suffice. The proof uses the linear map that advances a
reward by seven draws and restricts it to those boards. It never needs to
list the boards. `local_iff_shared` reduces an alternative set of weights
to one rational identity of functions on refill boards, and
`same_future_iff` gives a finite test for equality of bag-loss predictions.
A finite label may identify boards when those first D profiles agree.
`order_of_labels` bounds the recurrence order by the number of labels.
This equivalence preserves the probability of first loss in each bag.
Individual piece orders can produce different outcomes on the two boards.

`polynomial_certificate` produces P and Q for every valid solver, with
Q(0) = 1, degree(Q) ≤ D, degree(P) < D, and P = 0 exactly for universal
survival. `piece_polynomial_certificate` gives the corresponding result
for the full draw-by-draw sequence, with degree bounds of 7D. The first
draw occupies power zero. Multiply the series by the variable to put the
first draw at power one. For any family of such policies, `infimum_zero_iff` proves that
zero infimum of the exact discounted objective is attained by a surviving
member. The argument uses the universal positive gap
`z^(7N) / 5040^N` for any losing policy, where N = 1023²⁰ and 0 < z ≤ 1.
For a common bound D, `optimal_finite_policy` proves that even an infinite
nonempty policy family has a minimizer of the probability of losing in the
first D bags. The possible numerators are natural numbers over the common
denominator 5040^D. A value below 1 / 5040^D certifies universal survival.
[Polynomial and optimization criteria](Algebra/FirstLossBoundaryCertificate.lean) ·
[Exact transfer](Algebra/FirstLossTransfer.lean) ·
[Refill recurrence](Algebra/FirstLossBoundaryOrder.lean)

### First loss before the first return to empty

For a fixed valid stationary solver, let F record first loss by bag from
empty. Let A record first loss before the first live return to empty with a
fresh bag. Let R record those first live returns by their length in bags.
The exact formal-series identity is `(1 − R) F = A`. The first bag has
index zero in F and A. A return after k bags has index k in R. A loss
partway through a bag contributes even if later updates could clear the
board. No assumption about eventual return enters the proof.

All nonzero coefficients of R have index divisible by five. At refill k
occupancy is 28k modulo 10. Two visits to the same board therefore differ
by a multiple of five bags. The first-loss coefficients can be nonzero in
any bag. To prove universal survival, it suffices to prove A identically
zero for the chosen solver. In fact its first D zero coefficients suffice,
where D bounds the number of reachable live refill boards. Rebuild the Lean algebra with `make verify-first-loss-excursion-lean`.
[Excursion and return theorems](Algebra/FirstLossExcursion.lean)

### Bounding the recurrence on one refill phase

Choose r from 0 through 4 and count only live boards reachable after
r, r+5, r+10, … bags. Call this number C. Distinct phases have different
occupancy residues. All reachable refill boards therefore belong to exactly
one phase. If a shortest losing play passes more than C monitored refills,
it repeats a board and the intervening bags can be deleted. Its loss must
occur within r+5C bags. The least such bound over the five phases is at
most the total number of reachable refill boards.

For the full bag series, five applications of the bag transfer preserve
the chosen phase. Cayley–Hamilton on that space gives shared rational
weights at lags of five bags after the first r bags. In the formal
fraction, the denominator contains only powers divisible by five and has
degree at most 5C. The numerator has degree below r+5C. This gives a way
to exploit a small phase even if intermediate phases have many boards.
A small C for a surviving standard policy remains open.
Rebuild with `make verify-first-loss-phase-cutoff`.
[Phase partition, survival cutoff, and sparse fraction](Algebra/FirstLossPhaseCutoff.lean)

### Why the home phase needs more than the empty board

An S or Z tetromino has an overhang in every rotation. At least one placed
cell lies in a row that the hard drop cannot fill, so a cell survives line
clearing. The canonical Lean lemmas are `applyStep_S_ne_empty` and
`applyStep_Z_ne_empty` in `Proofs.Experiments.FiveBagReset` in the pinned
Lean checkout. The legal sequence that repeats O,I,J,Z,T,L,S can never
visit an empty board at a positive refill, regardless of the solver.

The last piece is uniform in a full bag. Averaging over each possible
draw gives a bound of 5/7 on the probability of surviving and ending
empty at any prescribed positive refill. A policy that allows only empty
surviving endpoints at bag five therefore survives n five-bag blocks
with probability at most (5/7)^n. Its exact probability is
(m / 5040^5)^n, where m counts surviving five-bag words. Its first-loss
probability in any later bag is the corresponding initial bag mass times
the same power. A successful phase-zero set must contain at least two
boards, including empty. Reachable boards at other phases may differ.
Rebuild with `make verify-first-loss-empty-target`.
[Five-bag renewal](Algebra/FirstLossSingleRefill.lean) ·
[Skew-piece obstruction](Algebra/FirstLossEmptyTarget.lean)

### Reversing a refill target

For a fixed target board, piece, rotation and column, reinsert the proposed
cleared rows and remove the piece at its proposed landing height. Each
cleared row must touch the new piece, since the previous board was settled.
There are 21 possible landing heights and at most 16 subsets of touched rows
on a 20-row field. Replaying the move retains exactly the physical predecessors.
The bound of 336 is per placement and target. It does not bound a whole bag.
[Inverse and size bound](Algebra/FirstLossRefillPreimage.lean)

At each draw the inverse takes a union over placements for the revealed
piece, then intersects across all possible reveals. After seven draws the
result is precisely the set of boards from which the player can force a live
return to the target with a refilled bag. A constructive certificate can assign
one board to each subset of a chosen bag, with a legal response for each
piece in that subset. Checking the response lands on the indicated child
covers every reveal order by induction. Repeatedly remove boards unable
to return to the current pool. Each strict pass removes at least one board.
The result is the largest self-sustaining refill family inside the starting
pool. Intermediate boards may leave the pool during a bag.
[Online bag equivalence](Algebra/FirstLossReverseBag.lean) ·
[Finite stabilization and maximality](Algebra/FirstLossRefillCore.lean)

For the pool of all boards on the playable grid, the empty board belongs to
this family exactly when some valid policy has zero first-loss series at a
specified positive discount. The converse constructs a finite witness from
safe full-bag states. A practical positive proof can use any smaller pool
that contains empty and satisfies the same inclusion. Membership for the full
grid remains unevaluated. [First-loss equivalence](Algebra/FirstLossRefillCompleteness.lean)

A target entirely in the leftmost column fails when Z is saved for last.
A rightmost-column target fails with S last. These exclusions apply to
arbitrary families on the respective wall, including boards with holes.
[Reserved-piece obstruction](Algebra/FirstLossSkewWalls.lean)

There is also a positive example at the smallest possible nonzero phase-zero
cell count. The bottom row has six consecutive cells and the row above
covers its middle four. For each of the seven last pieces there is an explicit
six-cell physical predecessor. For the two remaining pieces S and Z, the
same two-cell board supports both orders and reaches this same ten-cell shelf.
Add a supporting row with a four-cell gap at the right, and a single
eight-cell board handles all six orders of I, S and Z. The horizontal I
clears the supporting row whenever it arrives. Two further rows, with a shared
square opening across columns 8 and 9, extend the construction to all
24 orders of O, I, S and Z from one 24-cell board. Each piece has a single
rotation and column across all orders. The verifier checks the hard drops,
line clearing, liveness, and bag refill.
The 24 occupied cells and four remaining pieces pin this source to depth
31 modulo 35 in a new game. This follows from cell conservation and bag
cadence. Arrival at draw 31, or at any later compatible depth, remains open. [Shelf and four-piece proof](Algebra/FirstLossRefillShelf.lean)

Rebuild the Lean results with `make verify-first-loss-reverse-bag`.
The independent BendTT verdict for the existing `FirstLossSeries.bend`
entry still reports unsupported templates and rewrites. These reverse
results are independently kernel-checked in Lean.

### Prefix probability and Taylor coefficients

`first_loss_distinct_words` independently sums all length-specific words
recognized by the seven-way prefix tree. Its sum equals the natural numerator
used by `FirstLossSeries.loss_count`. Membership checks a replay under the
same fixed policy, with valid placement at every earlier step and a legal draw
followed by invalid placement or top-out on the final step. The tree is a
specification. The numerator recurrence computes without building it.
`first_loss_kernel_survives` and `first_loss_kernel_zero` prove the two
directions between vanishing counts and universal safety in the actual
runner. The reverse proof constructs a failing word from any positive count.
[Words and counts](Proofs/FirstLossWords.bend) · [Safety equivalence](Proofs/FirstLossSafety.bend)

`first_loss_valid_mask_prefix_count` counts legal words using the engine's
own draw operation. Every accepted branch consumes one distinct named piece.
An exhausted mask restores seven choices. The proof counts inputs independently
of play, so words with an early top-out still contribute to the denominator.
[Prefix count](Proofs/FirstLossPrefixes.bend) · [Bag validity](Proofs/FirstLossBagWidth.bend)

The Lean companion orders the pieces still in the bag and takes the next
digit as an index. `decode` is a bijection at every finite depth, including
from a partial bag. `bag_word_mass` gives any selected set of such words
probability `cardinality / bagCount` under the infinite product law.
`zero_discount_iff_survival` applies to any initially live predicate of a
prefix, with a failure recorded only at its first dead prefix. Every finite
witness has a cylinder of positive probability. Individual infinite streams
can have probability zero. The coefficient at zero is zero and the derivative
of order `n` at zero is `n! * taylorCoeff n`. The convergence radius is at
least one. Countable additivity also gives the total loss probability at one.
[First-loss measure](Algebra/FirstLossMeasure.lean)

### Which board features can determine a recurrence?

A list of `d` rational-valued features can overlap or take negative values.
Express the immediate loss fraction as a linear combination of the features.
For each feature, prove that its sum on successful successor draws divided by
*all* legal draws is another fixed linear combination, on a domain closed
under every successful successor. Then `feature_formula` computes each
coefficient, `feature_order` bounds its recurrence order by `d`, and the
first `d` zero coefficients suffice at the starting state. Conversely,
`dimension_from_minor` turns a nonzero determinant of order `k` in exact
time-shifted coefficients into a lower bound of `k` on every such feature
representation. Both directions concern one fixed policy.
`features_iff_recurrence` proves the converse for each dimension, including
zero. The features are the first `d` coefficient functions. Advancing one turn
shifts their coordinates, with the local recurrence supplying the last
coordinate. A common relation is required across the successful domain.
`dimension_of_delayed_loss` shows that a first nonzero coefficient on draw
`L` rules out every such certificate of width less than `L`.

A second finite cutoff uses positivity. The backward set at depth `d`
contains exactly the states with a positive first-loss coefficient among
the first `d` draws. Equal consecutive sets certify stabilization at all
later depths. On `N` complete states stabilization occurs by `N`, so a
zero window of length `N` at entry suffices without deriving polynomial
weights. For a smaller cutoff, equality of the two sets must hold across
the domain. Several zeros at the initial state alone do not establish it.
See `mem_doomed_iff`, `zero_from_stabilization` and `zero_from_state_count`.

`residual_succ` propagates the signed error of a candidate local identity
through one legal draw. If an identity first appears wrong at offset `i`
from a chosen state, `residual_witness` gives a successful path of exactly
`i` draws to a state where the unshifted equation is already wrong.
`recurrence_of_reachable` therefore needs the local identity only on
successful descendants of the initial state. Cancellation prevents inferring
that every descendant satisfies the identity from a zero error at entry.

[Feature certificate](Algebra/FirstLossClasses.lean)

For a common fitting placement the two parent skylines determine the landing
and the merged skylines. If neither placement clears, they agree on top-out
or on the successor's skyline, bag mask and line count. One physical pair with
equal skylines clears a different number of lines. A second pair clears the
same row and exposes different tops. The pairs satisfy the settled-board
validity checks. Reachability from a new game under a named policy is a
separate hypothesis. A deletion strictly below a column's top costs exactly
one unit of height irrespective of holes. These results isolate where a
stronger geometric invariant must account for the newly exposed surface.
[Skyline laws](Proofs/FirstLossSkyline.bend) · [Clear witnesses](Examples/FirstLossSkyline.bend) ·
[Buried clear](Proofs/FirstLossClearHeight.bend)

For a fixed online policy, the return bank has one row per complete raw state.
Each of its seven edges selects the policy move for the revealed piece. A
successful placement returns control to lookup at the actual successor.
Induction on the input word proves equality of both runners even on a word
with an unavailable reveal, where both use the same vacuity convention.
The raw universe has ten 32-bit columns and one 32-bit mask. The symbolic
list gives a finite existence witness. The proof never evaluates that list.
`first_loss_bank_from_zero` assembles the root witness from all-zero counts.
`first_loss_taylor_infinite_play` supplies those counts from the certified
recurrence and initial zero window. Both are conditional on the same policy.
[Bank compiler](Proofs/FirstLossBank.bend) · [Universe](Proofs/BoardUniverse.bend) ·
[Taylor certificate](Proofs/FirstLossSeries.bend)

### Which policies does column conservation exclude?

On a played move, the engine puts the shape's fixed column profile at the
chosen horizontal position. A vertical drop preserves its four cells and
every full row removes one cell from every physical column. The sum of a
column's deposits on an accepted history, plus its initial population, equals
its final population plus all lines cleared. From empty this gives each
column the common cleared-line count plus a remainder between zero and 20.
Consequently the difference between any two cumulative column loads is bounded
by 20. This proof allows holes, variable line counts and arbitrary bag order.
[Move ledger](Proofs/FirstLossColumnLoad.bend) · [Board-independent deposits](Proofs/FirstLossDeposit.bend) ·
[History ledger](Proofs/FirstLossLoadHistory.bend)

If each repetition of a block supplies `a` cells to one column and at least
`a+1` to another, 21 repetitions would violate that bound. Seven tetrominoes
supply 28 cells and ten does not divide 28. Thus for a fixed visible-piece
and bag-mask policy that ignores the board, repeating any one bag ordering
forces a failure by the end of bag 21, or earlier if the policy selects an
invalid move. A controller with memory or a policy that changes placements
in response to the board can vary its per-bag profile. More generally a
balanced period made from whole bags must contain a multiple of five bags.
`make verify-first-loss-drift` runs the Bend history proof and the separate
Lean arithmetic proof. The transfer between these statements is described
here in terms of matching mathematical quantities.
[Repeated load theorem](Proofs/FirstLossDrift.bend) · [Ten-column arithmetic](Algebra/FirstLossDrift.lean)

Run `make verify-first-loss-burial` for the three-lane opening, compressed
refill cover, safe three-bag policy, fourth-bag quota obstruction and
eventual zero burial for a bounded no-clear envelope.
`make verify-first-loss-profile` includes the odd-column cut theorem for
balanced five-bag blocks. `make verify-first-loss-envelope` composes the two
local modules with the checkerboard laws. It checks forced growth of the
unrevised skyline gaps, the recurrence bound on physical hole removal,
and the sufficient seven-draw endpoint guard. These targets use the sibling
pinned Lean project.

Run `make verify-first-loss-bag-roof` for the exact subset recurrence
on fixed piece placements, its column quota test, the exact joint-gap
guard on maximal attainable skylines, and the eight-vector opening proof.

Run `make verify-first-loss-policy-series` for the causal bijection between
legal piece streams and digits, the finite and infinite zero tests on a
standard Lean solver, the normalized polynomial fraction, its zero test and its exact order by degree,
exact Hankel tests given a proved order cap,
and the recurrence criteria on its actual Taylor coefficients and bag totals. The entry also checks the strict one-discount
bound and the strip policy’s exact monomial in the infinite-stream measure.

Run `make verify-first-loss-foundations` for the independent Bend verdicts
and Lean measure proof. `make verify-first-loss-classes` also checks the
signed feature bounds in the pinned Lean project.

For a fixed online policy, let `L_j` count prefixes whose first loss is on
turn `j`. In the first bag the number of complete orders that fail is
`720 L_1 + 120 L_2 + 24 L_3 + 6 L_4 + 2 L_5 + L_6 + L_7`. For later
bags shift the seven turn indices by the number of previous draws. Each
failing prefix has one completion per ordering of its unseen suffix. Surviving
orders contribute their endpoint weights, with multiplicity. On the first
bag, dividing by 5,040 gives its loss probability. For bag number `b` counted
from one, divide the first-loss numerator by `5040^b`.

The [bag decomposition and zero laws](Proofs/BagLossSeries.bend) use
`width = 7` or `width_minus_one = 6`. The arbitrary positive block width in
the induction lets the checker reason symbolically. Only width seven has
the complete-bag interpretation. The actual game state flows through every
successful move, including refill. Zero in every bag is equivalent to
prefix safety from `G.init()`. The executable `boundary_loss` carries only
surviving endpoints across earlier bags and counts first losses in the
requested bag. The law `bag_loss_boundary_exact` proves this recursive
calculation equals the direct turn count at every index. A recurrence on
this operator plugs into `bag_loss_boundary_certificate`. A concrete policy,
its recurrence and the initial zero window remain open.

For individual draws, `first_loss_at_checkpoint` splits the numerator at any
earlier depth. Each surviving prefix contributes the continuation count from
its exact board and remaining bag. At depth seven from a new game, the next
draw refills the bag. This counts distinct input orders even when their
endpoint boards coincide. The result uses the same `FirstLossWords.mass`
as `FirstLossSeries.loss_count`. Run
`./scripts/check.sh Proofs/FirstLossCheckpoint.bend --verdict` to verify it.
[Bend checkpoint law](Proofs/FirstLossCheckpoint.bend)

The five-lane opening from `Game.init()` survives every first-bag order.
Its exact endpoint population contains 2,520 orders at `t_first()` and
2,520 at `z_first()`, both with exhausted masks. The certificate replays
the actual draw and placement. At successive depths it groups prefixes
into 1, 7, 22, 40, 45, 31, 12, and 2 distinct live states, retaining the
number of histories that reach each. The kernel checks the intermediate
equalities before composing the seven draws. [Opening population](Examples/OpeningPopulation.bend)

Fix any continuation policy of the existing `Value.step` type, and let
`j = 0` mean its first draw after refill. The first-loss numerator on draw
`8 + j` from empty is `2520 * (T[j] + Z[j])`, where `T[j]` and `Z[j]`
are that policy's exact numerators from the two endpoints. For example,
a single losing continuation at either endpoint occurs after 2,520
distinct first-bag orders. Both counts must vanish at each offset to
obtain infinite play with this opening. The continuation may also use a
different policy at each endpoint. It chooses once by comparing the
observed board and bag at refill and remembers that single choice for
the rest of the game. This version permits one bit of policy memory
after the opening, even if the two continuations later reach the same
visible turn. BendTT checks both directions for the combined series.
If all its coefficients vanish, each selected policy survives every
legal suffix from its endpoint. Conversely, survival of both policies
forces every coefficient to vanish.
Run `make verify-first-loss-opening` in `proofs-bend` for the independent
kernel checks.
[Population transfer](Proofs/FirstLossPopulation.bend) ·
[First-loss and zero equivalence](Proofs/FirstLossOpening.bend)

A winning strategy table has three first-loss consequences. Each offset
inside the checked interval has zero first losses. At the end of the
interval, the count for any future observation depends only on valid
exhausted states in the table's target. In particular a zero continuation
on that target gives a zero count for the entire handoff. Each step uses
the table's selected move on the revealed piece.
[Finite window](Proofs/FirstLossTable.bend) · [Handoff](Proofs/FirstLossTableHandoff.bend)

The concrete second-bag table covers seven more draws from either
five-lane opening endpoint. Its 473 rows are checked in groups of four
against the original table; the last group checks the entire remaining
list. On later refills the table's default move admits a common losing
suffix. Its final draw is S, after two OISZTLJ bags and OI. The suffix
also loses before returning to an empty-board refill. From each opening
endpoint, the initial seven zeros and that loss force a reachable
pre-return state with seven zeros followed by a positive eighth count.
The table certificate and losing word have separate kernel checks.
The final concrete composition is checked by the Bend frontend.
[Threshold obstruction](Examples/SecondBagGap.bend) ·
[Second-bag window](Examples/SecondBagWindow.bend) ·
[Table certificate](Proofs/ChainLink1Check.bend) ·
[Losing suffix](Examples/SecondBagLoss.bend)

For an unbounded run the same table must be able to renew its certificate
on every landing. Each return takes at least one draw and its length may
depend on the landing. Induction on the input word therefore covers any
finite prefix. For a finite refill family, a single closure equality
supplies the repeated seven-draw returns. Positive entry and closure give
zero first-loss coefficients at every offset for the executed policy.
[Renewal and entry](Proofs/FirstLossRenewal.bend)

Bend also splits the actual first-loss count at each individual draw
according to whether a successful placement has already reached a target.
The target can inspect the board and remaining bag. The after-return term
resumes from the full state reached on that history. A failing word then
identifies either an opening loss before a return or a target and suffix
that lose before the next return. Proving both kinds impossible supplies
the root infinite-play theorem under the same policy. This argument
includes plays with no return. For a return to empty just after a bag,
one opening obligation is necessary and sufficient. The game starts
with mask 127 and records an exhausted bag as zero. Both yield the
same next visible turn. Equivalently, for the chosen policy every
first-loss numerator before that return must vanish. The converse follows
from nonnegativity of the exact count partition. A finite initial
window suffices if the next coefficient must vanish at every pre-return
state with this zero window. The witness for a failed extension gives
the actual prefix, board and remaining bag. Every safe policy meets this
extension condition for every width, including zero.
[Pre-return cutoff](Proofs/FirstLossExcursionCutoff.bend) ·
[Coefficient equivalence](Proofs/FirstLossExcursionZeros.bend)

The extension condition also has an exact algebraic formulation in Bend.
At each state reachable before returning to empty, bound the next count by a
weighted sum of the preceding d excursion-loss counts. Natural weights may
depend on the state. A zero window then forces the next count to vanish.
Conversely, if the zero window always extends, one explicit constant
of `7^(d+1)` works at every state and every earlier index. There are at
most seven possible reveals per draw, so the next first-loss count cannot
exceed this constant. If any prior count is positive, its term alone
covers the next count. If all prior counts vanish, extension gives the
inequality. Thus there are no weights to fit. What remains is to prove
the inequality for a chosen policy at every reachable pre-return state. [One-sided excursion bound](Proofs/FirstLossExcursionBound.bend)

For a fixed online policy, let `F[n]` count legal piece prefixes that first
lose on draw `n` from a new game. Let `A[n]` count the ones that lose
before their first live return to the empty board with an exhausted bag.
Let `R[j]` count prefixes that make this first return on draw `j`. For
one-based draw numbers, Bend proves

```text
F[n] = A[n] + sum of R[j] * F[n-j] over 1 <= j < n.
```

Every losing word after a return has a unique first-return prefix. The
same policy sees the same next turn from an exhausted empty board as it
does from a new game, so the continuation contributes exactly `F[n-j]`.
All three quantities count words with multiplicity. If there is an earliest
losing draw, its multiplicity is already present in `A`. The reconstruction
proof also runs the equation forward. Given the next excursion-loss count
and return weights, multiply the weights by previously recovered loss
counts in reverse order and add the excursion-loss count. BendTT proves
this reproduces every entry of the full first-loss series at any finite
horizon. Obtaining the two input series for a policy remains a separate task.
[Coefficient reconstruction](Proofs/FirstReturnReconstruction.bend) ·
[New-game identity and earliest loss](Proofs/FirstReturnEmpty.bend) ·
[First-return counts](Proofs/FirstReturnConvolution.bend) ·
[Finite zero windows](Proofs/FirstReturnWindow.bend)

A positive return count supplies a physical play history of that length.
Equal-area refill histories take a multiple of 35 draws, since bags supply
seven pieces, each piece adds four cells, and each row clears ten. Thus
only positive multiples of 35 contribute to the sum. In particular,
`F[n] = A[n]` on draws 1 through 35 even for a policy that loses immediately
on some draws. On draw 36 the first possible extra term is `R[35] * F[1]`.
This restriction says when a return *can* contribute. Proving that a policy
survives the initial excursion at every length remains open.
[Physical witness](Proofs/FirstReturnHistory.bend) ·
[Return-length support](Proofs/FirstReturnSupport.bend) ·
[Five-bag restriction](Proofs/FirstReturnCadence.bend)

The two-trace five-bag policy gives an exact example. Checking all seven
reveals on each successive frontier leaves exactly two first returns and
no other live prefixes after 35 draws. Consequently for this specific
policy `F[35*k+n] = 2^k * F[n]` for every draw `n >= 1`. Five starting
pieces fail immediately, giving exactly `5 * 2^k` first losses on draw
`35*k+1`. This is an exact order-at-most-35 recurrence with a nonzero
loss series. Reproduce it with `make verify-first-return-five-bags`.
[Block transfer](Proofs/FirstReturnPeriodic.bend) ·
[Five-bag certificate](Examples/FirstReturnFiveBags.bend)

A hard-dropped S or Z cannot finish a perfect clear on a live board with
all completed rows removed. At the shared drop height one sprite column
remains lower than its neighbor. An empty result after clearing would
require the merged columns to consist of exactly the same full rows. It
follows that an empty-board return history cannot end with a skew piece.
This rules out an empty refill at every bag boundary on inputs whose bags
end in S or Z. Such legal orderings belong to the universal adversary.
[Hard-drop obstruction](Proofs/FirstReturnGeometry.bend) ·
[Last piece of a history](Proofs/FirstReturnLastPiece.bend)

Two restart states can share a renewal calculation. Starting at any board,
advance the fixed policy up to a chosen draw, stopping each live prefix on
its first visit to either target. Record the two counts separately at each
draw and retain the complete list of prefixes still outside at the cutoff.
To recover a later loss count, multiply each hit count by the loss count
from its target at the remaining horizon. Add the loss counts from the
surviving prefixes at the cutoff, retaining repeated states. The identity
holds for overlapping targets by assigning a shared hit to the first one.
In particular it covers inputs on which neither target is ever reached.
[Two-target renewal](Proofs/FirstReturnPair.bend)

The stored two-trace policy exercises two distinct return times. Use the
nonempty board from the canonical trace's first refill as one target and
the empty refill as the other. One prefix hits the first board on draw 7.
The reverse trace continues outside both until it hits the second on draw
35. No live prefix is left at that cutoff. Each later first-loss count
therefore has one contribution from each restart, with a 28-draw difference
between their remaining horizons. Run `make verify-first-return-pair` for
the identity and the five-bag receipts. [Checked schedule](Examples/FirstReturnPair.bend)

Run `make verify-first-return` in `proofs-bend/` for the native renewal
proofs and the five-bag spacing theorem. Run `make verify-first-loss-excursion` from
`proofs-bend/` to replay these BendTT checks.
[Empty-refill theorem](Proofs/FirstLossEmptyExcursion.bend) ·
[Count partition](Proofs/FirstLossExcursionMass.bend) ·
[Excursion safety certificate](Proofs/FirstLossExcursion.bend)

The [mass conservation proof](Proofs/BagLossMass.bend) assigns weight one
to failure and to each live endpoint. Every policy on every fresh board
then contributes exactly 5,040. It proves that each draw removes one named
piece and one physical mask bit, and that placement preserves the mask.
The common-denominator law also proves that each prefix denominator times
the number of suffix completions equals the full-bag denominator.
With an indicator for endpoints outside a candidate family, zero weight
certifies a loss-free handoff into that family. The [refill control](Examples/BagLossSeries.bend)
admits just one first-bag order. Its seven possible next reveals all fail
on turn eight and account for 5,040 complete second bags.

## Value functions for online safety

Let `t` be the current `Game.Turn`, which contains the exact board, the
remaining bag after the draw, and the revealed piece. For a pure score `F(t)` and a positive
threshold `c`, admit a pre-draw state when it is valid and every legal draw
leads to a turn with `F(t) ≥ c`. An exhausted bag refills on the next draw.
The proof obligation at a qualifying turn is

```text
For every qualifying turn t:
  choose one legal hard drop a using t alone.
  Its exact successor s must be valid.
  For every p that can legally be drawn from s:
    F(draw(s, p)) ≥ c.
```

For an action, take the minimum of the successor turn scores, capped at `c`.
An invalid placement, top-out or inadmissible successor gives zero. Then
take the maximum over the placement representatives for the *current*
piece. Call this continuation operator `T_c`. The inequality
`F(t) ≥ c ⇒ T_c(F)(t) ≥ c` supplies the local obligation. Scores can vary within the region as long as
every step preserves the threshold. Any fixed tie rule among passing moves works. Choosing a separate move for each later
draw would reverse the quantifiers and give the policy lookahead.

The finite-prefix induction starts at an admitted pre-draw state. For actual
new-game survival, every first draw from `Game.init()` must pass the
threshold. After a legal draw, local closure supplies a successful placement
and puts its complete successor back in the pre-draw region. The same
argument applies to each remaining draw. Every loss would appear in a finite
prefix, so all-prefix safety gives survival for every legal infinite stream.

An exact turn support can be checked in batches. Every batch uses the same
complete admission support while checking that each of its assigned turns has
a preserving placement. `value_keys_append_closure` combines those checks over
the appended work lists, so a placement may lead to a turn checked in another
batch. When the admission support is that appended list, the combined check
supplies the closure premise of `value_keys_verified_new_game`. Entry from the
actual initial state still has its own check.

### Learned value model

[`Training/Features.bend`](Training/Features.bend) encodes the visible
`Game.Turn` as 200 column-major occupancy bits (bottom cell first), seven
one-hot current-piece bits, and seven remaining-bag bits. The board dimensions
are 20×10. Piece positions follow `Game.piece_mask`. The encoder has no preview
or knowledge of the hidden order within the bag.

[`Training/Model.bend`](Training/Model.bend) holds 26,305 F32 parameters. The
first 64-unit ReLU layer projects the binary input by visiting occupied
indices directly, in feature order. The encoder keeps those indices for the
input-layer gradient. The residual block applies parallel 64-unit value and
gate projections to the first activation. The SwiGLU output is
`value × gate × sigmoid(gate)`, element by element. The two projections
share each input read and retain the summation order of each dot product.
A 64-unit linear layer consumes the product, then the skip adds the first
activation. A scalar linear readout produces the logit, and search uses its
sigmoid as a value estimate.

[`Training/Search.bend`](Training/Search.bend) offers uniform and
height-and-holes priors over distinct successful hard drops. Both modes sample
the chance edge from the complete legal draw catalogue. The guided prior
decays with the increase in board cost relative to the cheapest successor,
with a positive floor. Guided PUCT uses this prior to allocate simulations from
the first visit. The value of a terminal turn is zero. A surviving move backs up `(1 − γ) + γ × child` with `γ = 0.99`, and a live leaf can use the
model estimate. The actor plays the root move with the most visits. Uniform
training uses that edge's mean backed-up value. Guided training and heuristic
warm-up use the discounted return observed in the episode. At the cap,
the return ends with the last played piece. The episode records a horizon
cutoff or a top-out. An exhausted work budget yields `unknown`, which
rejects the learner round.

The `quality` policy keeps the guided prior and supplies a blended immediate
reward to both search and observed episode targets. With quality weight
`α = 0.05`, a successful placement earns `(1 − α) + α × q`. Both paths back
up `(1 − γ) × reward + γ × continuation` using `γ = 0.99`. Top-out earns zero
and ends the return. A capped episode retains its observed discounted prefix.

[`Training/Reward.bend`](Training/Reward.bend) computes `q` on the settled
board before the next draw. It weights normalized headroom and inverse buried
hole depth at 40% each. The remaining 20% is the worst fraction of surviving
placement representatives among legal next draws. At height 16 or below,
every representative has room for a four-cell drop. Taller boards use
canonical placement and clearing to count the options. A search edge caches
its reward for its frozen objective. Quality-mode episode receipts append
mean raw board quality per successful placement.

`quality-dellacherie` uses the same scalar reward and derives its move prior
from the six Dellacherie placement features. [`Training/Prior.bend`](Training/Prior.bend)
counts horizontal and vertical transitions, holes and cumulative wells in the
cleared board. It takes landing height from the hard drop and measures eroded
cells on the board before clearing. Each candidate is scored once. Priors
decay with cost above the cheapest candidate and retain a positive floor.
The quality training, resume and frozen loss modes accept the
`-dellacherie` suffix to select this prior. The feature definitions follow
Thiéry and Scherrer’s account of the Dellacherie controller. [Building Controllers for Tetris](https://journals.sagepub.com/doi/10.3233/ICG-2009-32102)

[Training/BoardEnvelope.bend](Training/BoardEnvelope.bend) optionally
restricts the settled height and total number of buried empty cells after the
canonical hard drop and line clear. In quality, worst-case, and counterexample modes,
search expansion, early terminal detection, actual placements and repair
alternatives all use this filter. A turn with no admissible move is terminal
for the constrained policy. Board limits are run settings. Use the same
settings when resuming or replaying a constrained run.

[Training/SurvivalTeacher.bend](Training/SurvivalTeacher.bend) computes
the worst-case finite survival target. After each candidate placement, it
requires a preserving placement for every legal next draw, for up to three
future draws. The root retains the placements with the strongest guarantee.
The model fits the guaranteed number of placements divided by four, counting
the current placement. A turn with no admissible placement has target zero.
PUCT retains the Dellacherie prior to choose within the best class. Fitting
these targets improves the learner's estimate of short-horizon survival.
Checking all future bag sequences requires separate entry and closure
verification.

[`Training/Actor.bend`](Training/Actor.bend) gives each actor an independent
model allocation, game draw stream and search stream. Each round starts from
one learner snapshot. The runner can generate several waves of actors from
that snapshot before the update. [`Training/Replay.bend`](Training/Replay.bend)
consumes episodes in seed order, using bounded microbatches. The accumulator in
[`Training/Train.bend`](Training/Train.bend) retains the unchanged model, one
gradient sum and a sample count across chunks. It computes the mean gradient
and loss and advances Adam once for the whole round. An empty effective batch
does not advance Adam. Model storage and backpropagation scratch are independent
of batch size. The runner holds the current wave's episode records. Increasing
the wave count grows the effective batch at fixed concurrent actor count.
For a fixed seed sequence and work budget, regrouping episodes across waves
preserves the accumulation order and the optimizer update.

[`Training/Checkpoint.bend`](Training/Checkpoint.bend) stores a little-endian
header with the format tag, parameter count, optimizer step, next actor seed
and two Adam decay powers. It then stores the weights and both moment vectors
as F32 words. Resume restores the learner and next seed. Pass the same
episode count per update, episode cap and search settings for a reproducible
continuation. Regrouping actors and changing microbatch width preserves sample
order and the resulting update. The runner accepts the SwiGLU architecture
tag `TKSG`. Checkpoints from ReLU runs need their original runner.

The [training launcher](scripts/run-value-training.py) writes one JSON Lines
snapshot at startup, each reporting interval and exit. It reports the active
phase, completed optimizer step and loss, episode outcomes, pieces, samples,
search simulations and throughput since the previous snapshot. Rollout counts,
average pieces and board quality are cumulative for the invocation. Board
quality is weighted by successful placements and is available in quality modes.
Line clears come from canonical successful placements, including the last
placement of a capped episode. The log reports the cumulative row count,
`line_clear_rate` (lines cleared divided by pieces played over reported
episodes), and lines per second since
the previous snapshot.

The learner reports aggregates after each replay wave. `batch_step` and
`batch_samples` identify the current accumulation. Batch statistics include
mean cross-entropy, predicted value, target, and the mean Bernoulli entropy
`−p log(p) − (1−p) log(1−p)` in nats. The board statistics use the replay
positions before the actor's move. Stack height is the highest occupied row,
holes are empty cells below a column's top, and bumpiness sums the absolute
height differences of adjacent columns. The snapshots carry the latest
available batch while actors or the learner are busy. Throughput counts
completed work received in that interval, so it can be zero during a long
wave. Averages awaiting their first observations are `null`.

Counterexample training uses the same Dellacherie actor, optimizer and
checkpoint. [The miner](Training/Counterexample.bend) tries each available
next draw through the canonical game and the frozen production search.
It takes an immediate top-out or keeps the successor with the greatest
stack and hole pressure. Search visits are bounded to 256 draws, and the
saved piece order must replay to the same final top-out. Unknown outcomes
and capped attempts provide no examples.

The repair search considers up to eight alternative placements at each of
the previous fourteen decisions. A candidate must survive the recorded
suffix plus seven new draws and an independent continuation of matching
length under the frozen actor. The learner uses the existing discounted
reward on the original losing successor positions and the two surviving
continuations. The shared decision turn is omitted from both branches.
[Replay](Training/CounterexampleReplay.bend) limits these examples to one
tenth of the effective batch and at most 32 copies of each case. Copies
of the combined set of distinct repairs are added as whole sets. If one
set would exceed the cap, the optimizer receives only ordinary examples
and the progress log still reports the verified repairs and retests.
The default is one probe per update. `TETRIS_COUNTEREXAMPLE_PROBES` accepts
1–16 probes on the same pre-update model, with separate search seeds.
The probes split across native workers and combine results in seed
order before deduplication and Adam.
The exhaustive miner evaluates all available draws. The mixed miner
cycles through exhaustive, two-candidate, three-candidate, and
three-candidate probes. Screening first checks canonical placements for
every available draw. An immediate top-out is kept. Otherwise the
available draws are ranked by the cost of their cheapest legal
afterstate, and full PUCT evaluates the highest-cost draws on the
shortlist. Both modes replay-confirm a top-out with the production actor.

Duplicate draw strings within that update count as attempts but supply
no additional training samples. It retests
the exact witness after the Adam update. These are finite replay checks.

Progress reports attempts, confirmed top-outs, verified repairs, shortest
trace, injected samples, post-update replay outcomes, and the time spent
mining and checking repairs. Ordinary batch
loss is logged separately from mixed loss. The witness CSV records the
optimizer step, search seed, full draw string, repair distance from the
failure, and the replacement rotation index and column. A zero distance
denotes a witness without a verified repair.

The training executable's `loss` mode scores deterministic heuristic episodes
on the seed argument. With an optional second checkpoint it uses a frozen
guided PUCT actor to generate the targets. It prints the sample count and
mean cross-entropy after the episode receipts. Use the same held-out seeds,
episode cap, and target policy across checkpoints to measure fixed-label loss.
`loss-quality` takes both the evaluated checkpoint and a frozen checkpoint for
generating quality-policy episodes and their targets.

[`Training/Candidates.bend`](Training/Candidates.bend) uses a threshold to
propose an exact turn support from supplied observations. `verified` requires
both closure over all legal draws and entry from `Game.init()`. The
[`training_verified_support` law](Proofs/TrainingSearchLaws.bend) derives safe
finite prefixes from those checks. A model estimate or sampled success alone
carries no survival guarantee.

Horizontal reflection preserves settled-board height and hole counts for
any configured training envelope. The checked guard also preserves the
reflection of successful, invalid, and losing outcomes. Together with the
game's reflected draw and placement laws, this permits checked capped
policies to be reflected when replaying the opposite board orientation.
See the [training envelope laws](Proofs/TrainingEnvelopeLaws.bend) and
the [game reflection proof](Proofs/ReflectionGame.bend).

The [native inference benchmark](Examples/RunValueBench.bend) accepts a
log₂ partition count and the number of repetitions of its three fixed turns
per partition. Use the same partition count and repetitions across backends.
Build with `./scripts/bend Examples/RunValueBench.bend -o "$run/value-bench"`
and compare `+RTS --threads N --gpu off` with `+RTS --gpu on` on a Metal host.
The Metal path keeps the compiler-generated `.gpu` file beside the executable.

### Ten refinements

| Pass | Result and entry |
| --- | --- |
| 1. Score domain | `Game.Turn` is the observed state. `value_indicator_exact` proves that a Boolean region fits a numeric score with threshold one. |
| 2. Adversary | `value_min_threshold` gives conjunction over scores. |
| 3. Player | `value_max_threshold` gives existence of a passing option. |
| 4. Bag and refill | `value_next_draw_floor_exact` connects the capped minimum to accepted draws in the actual bag transition. Rejected draws contribute no obligation. |
| 5. Real moves | `value_continuation_exact` and `value_score_selects_safe_successor` connect the threshold test to actual placement, admission, and deterministic choice. |
| 6. Closed region | `value_atlas_region` and `value_atlas_step` embed a checked finite Atlas as a binary value. A reusable prefix proof can also be specialized to a different score and a checked local closure theorem. |
| 7. Entry | `value_atlas_all_prefixes` applies the induction from the actual init. `value_keys_verified_new_game` checks the same implication from exact turn keys and derives each move from the score. |
| 8. Algebraic representation | `value_polynomial_union` proves OR on numeric indicators. Exact key tests and this operation express any finite support. |
| 9. Return | `value_rank_bounds_outside_steps` bounds consecutive transitions whose natural-number rank strictly decreases. An application must prove the decrease and successful play for each outside transition. |
| 10. Limits and discovery | `value_piece_changes_one_step_survival` distinguishes two otherwise identical turns. Finite-horizon elimination below explains how to discover the exact region in principle. |

For an explicit value support `keys`, `keys_entry(keys)` checks all seven
first draws. `keys_closed(keys, keys)` checks closure at every listed turn.
The resulting player derives each move from the score. It stores no placements.
`value_empty_support_rejects_entry` checks that vacuous closure on an empty list
cannot supply initial coverage. This list implementation is a reference verifier
for exact support.

The template arguments to the evaluator and prefix proof allow a concrete
Bend function to be checked with its own separately proved closure argument.
The public floor and continuation laws exercise these templates with the
Atlas evaluator. The general statements about winning sets and expression
size below are mathematical arguments.

### Exact values, algebraic values, and finding a compact candidate

There are at most `7 × 2^6 × 2^200` visible turns in the admitted game graph.
The revealed piece cannot also be in the remaining mask. Define the Boolean
horizon score from the top value `F_0 = 1`, then iterate `F_{n+1} = T_1(F_n)`. Each iteration
keeps exactly the turns with a successful move against all next draws of
the previous layer. By induction this characterizes survival for another
`n+1` completed placements. The operator is monotone because increasing
scores can only raise minima and maxima. The Boolean layers therefore
descend and stabilize after at most the number of visible turns with
distinct removals. At the fixed point, any first qualifying move is a
positional strategy. Every winning turn lies in every finite layer, since
its winning strategy also survives each finite horizon. These two arguments
give the exact winning region, even if the original winning strategy used
history. A finite layer may still include turns that fail a longer horizon.
For the general safety-game argument, see
[Finkbeiner, Infinite Games, §3.2](https://finkbeiner.groups.cispa.de/teaching/infinite-games-16/lecture-notes.pdf).

The exact winning-region value can therefore use only 0 and 1. Any finite
support can be expressed as an OR of full-turn equality indicators. For
bits, replace OR with `x + y - xy`. For a full key encoded by bits, its
equality indicator is the product of the matching literals `x_i` or
`1 - x_i`. This yields a finite algebraic expression over board, mask and
piece bits whenever there is a winning region. It can be as large as a
table. A small codomain says nothing about expression size, evaluation
cost, or whether init belongs to the winning region.

A compact sufficient score may describe a smaller invariant. To verify one,
prove closure symbolically, or enumerate a finite carrier and prove that it
covers all turns the score admits in the claimed domain. Check every legal
next draw after one deterministic placement. A sampling miss, a good mean
score, or long survival on a finite stream supplies no universal premise.
For example, on the same shaft board with the same post-draw bag mask, a
vertical I survives and an O has no successful placement. A score that
ignores the piece cannot encode both one-step labels exactly. The shaft
comparison is on a constructed board.

An invariant may stay at the same score indefinitely. If the objective also
requires a return to a chosen target, add a separate natural rank on the
outside states, require positive outside rank and strict decrease on each
outside-to-outside transition, and allow the rank to reset after reaching the
target. With successful steps guaranteed, a starting rank `r` then forces
entry within `r` completed placements. This permits bounded renewal while
keeping the safety proof independent of the choice of target.

## Markov state and positional safety

Before a draw the state is the board and the remaining bag mask. It determines
exactly which next pieces are legal, including refill when the mask is zero.
After a draw the decision state is the board, the updated mask and the current
piece. Given the chosen rotation and column, these data determine the complete
outcome. `markov_same_state_same_step` checks the exact draw and outcome
congruence. `markov_history_splice` lets any certified successful suffix
follow any successful history ending at its starting state. The
[examples](Examples/Markov.bend) reach exactly the same state by playing
O then I or I then O, then play the same T. Another example shows how
different masks on the same board change the legal draws.

For any winning history-dependent strategy, take the complete states it
reaches under all legal draws. For each such state, select one of its
histories. The strategy after that history gives a successful action for
each possible current piece and lands in the same reachable set. Matching
states have the same successors, so a fixed selector can choose the first
successful move into that set. Starting from init, all its legal prefixes
stay in the set. The finite board and mask let this set be represented by a
list. Thus history adds no power for indefinite safety if a winning strategy
exists. This is the positional-strategy argument for this safety game.
See [Finkbeiner, Infinite Games, §3.2](https://finkbeiner.groups.cispa.de/teaching/infinite-games-16/lecture-notes.pdf).

In Bend, `Predecessor.closed` checks a supplied list for admission and an
in-set reply to each legal draw. `markov_selector_closed_step` proves that
`choose_in_set` selects such a reply, and `markov_positional_from_closed`
checks all finite legal prefixes from any member. In an admitted state at
least one piece can be drawn because a nonzero valid mask contains a live
piece and zero refills. The theorem checks the constructive part for a
supplied family. The passage from an arbitrary winning strategy to a finite
family is the mathematical argument above. A concrete winning family
containing `Game.init()` remains open.

Here the Markov statement concerns the game's available transitions.
An adversary may choose among those transitions using history. Under
independent uniform bag shuffles the next-piece distribution is uniform on
the effective remaining mask, so the same state also determines the
conditional transition probabilities for that draw model.

## Linear policy on raw board bits

[Linear](Tetris/Linear.bend) uses the first context matching the current
piece and the post-draw bag mask. Its score vector is in
`Predecessor.actions(piece)` order. That list covers the in-bounds placements
with rotation representatives. Missing contexts and scores use zero. Equal
scores go to the earliest action. The selector ranks the current board, and
the verifier plays the action that wins the ranking.

A form has a bias and sparse weighted cell tests. All scores use exact
naturals. An occupied test contributes `w * x`, where `x` is a board bit.
An empty test contributes `w * (1 - x)`. A negative coefficient `-w * x`
therefore uses an empty test and a bias adjustment of `-w`. Shifting all
biases in one context by the same constant makes them nonnegative and
preserves every ranking. Cells outside the playable 20×10 board read empty.

To verify a candidate, supply its coefficients and a list of exact visible
turns. `Value.keys_entry` checks all seven opening draws. `Linear.closed`
replays the argmax for every listed turn, requires an admitted successor,
and checks every legal next draw against the same support.
`linear_verified_new_game` gives universal finite-prefix safety when both
checks pass. A finite example checks that the verifier rejects a scored
move leaving the support even when another candidate could preserve it.
[Selector examples](Examples/Linear.bend)

For a prescribed move, requiring its score to exceed each rival score by
one is a system of linear inequalities on the coefficients. If a safe set
permits multiple choices, a fit needs one preserving move to outrank the
unsafe ones under the actual tie rule. The verifier checks that condition
by replaying the fixed policy. It never searches for a replacement move
during acceptance. The policy uses one affine form per action and context.
The larger construction with a bank of nearest-key forms can represent
arbitrary finite policies, and its size can grow with the support.

### Refinement by taking the maximum of affine forms

Each action can use a short list of affine forms and score its board by the
maximum. The single-form case preserves the exact move, including ties and
missing slots, by `linear_singleton_banks_same_move`. With a fixed bank
configuration, `linear_banks_markov_choice` checks that equal visible turns
select the same move. A context-dependent policy must choose its bank
configuration from the visible piece and bag, and keep those tables fixed.

The four-board T→O witness below is repairable with only one extra form.
Let `x` be row 17 of column 0, and `y` row 19 of column 2. Score the 90°
move by `max(x + 1 - y, 1 - x + y)`, and the 270° move by 2.
When the bits differ the scores tie at 2 and the earlier 90° move wins.
When the bits agree the 270° move wins. The
[checked repair](Examples/LinearTail.bend) ranks the full T catalogue
and selects the required surviving move on all four boards. The models
still read raw board bits and constants. The max adds a piecewise-affine
decision boundary.

A search for compact policies can start with one form per move and use an
obstruction to identify where more forms are needed. A proposed bank must
still be checked using the actual selected move over a closed family and
all seven initial draws. The local repair covers the two-drop witness.

### Obstructions to a raw-bit affine policy

For a fixed current piece and post-draw bag mask, compare two actions in
catalogue order. Write `D(board)` for the earlier action's score minus the
later action's score. If the raw bit vectors satisfy `A + B = C + E`
coordinatewise, the affine difference has equal sums over the two diagonals.
Requiring the earlier action at A and B imposes a nonnegative sum. Requiring
the later action at C and E imposes a strictly negative sum, because
the earlier action wins a tie. One strict inequality on the second diagonal
already suffices. The proof also covers scores with complement terms,
arbitrary biases and repeated coordinates.

`linear_balanced_diagonals` proves equal score sums from per-cell balance.
`linear_opposite_diagonals_impossible` proves the contradiction under two
forms' balance premises. `linear_first_column_swap_impossible` constructs
balance for arbitrary original boards and affine forms when C and E
are formed by swapping the first columns of A and B. The local algebra applies
to the raw pre-placement board scores, with the same two forms at all four
turns. `linear_zero_scores_lose` checks one concrete instance from empty,
where the zero-score policy loses on two full bags in standard piece order.

#### A two-drop witness in the actual engine

[LinearTail](Examples/LinearTail.bend) supplies four admitted boards with
52 occupied cells each. The pre-draw mask is 17, so drawing T legally leaves
only O. The two swapped boards exchange column zero of the originals.
The ordinary check of `Proofs/Linear.bend` imports the fixture and checks
all 34 representative T moves, followed by all nine O placements as
needed. The surviving T moves are:

| Boards | Only T move allowing an O placement |
| --- | --- |
| Both originals | 90° rotation, column 0 |
| Both first-column swaps | 270° rotation, column 0 |

On the lower-front swapped board, the 90° move survives T and strands O.
The witness therefore exercises the forced next draw. It grants the
player any successful O placement after T, regardless of its score.

`linear_tail_affine_pair_impossible` proves that comparing the two T forms
cannot pass on all four boards. In a full argmax, every surviving first
move must be the indicated singleton, and that move would also win the
ordered comparison with the other rotation. Both forms are fixed because
all four turns share the same visible piece and mask. Thus one affine
form per action cannot cover all four admitted turns, even for this
two-drop horizon. Reachability and adversarial forcing from empty remain
open. Area conservation gives a lower bound on reachability. If `b` bags
have finished before this T draw, then `7b + 5` pieces have been played.
For `r` cleared rows, `4(7b + 5) - 10r = 52`, so `b ≡ 4 (mod 5)`.
The first possible history therefore has 33 placements.

The fixture came from a bounded native Bend probe. The first four columns
varied over patterns in rows 16–19. The other six were fixed to row 19 or
to rows 18–19. The scan held a pair of column-zero patterns fixed while
enumerating the other three columns, and sought a reversal of distinct
singleton winners. A single-drop scan completed that domain without a
witness. The two-drop scan fixed O as the remaining piece and stopped at
the first witness for T. Padding some lower cells gave all four boards
equal area, and Bend replayed the padded boards independently.

A global negative result would require, for every fixed coefficient assignment,
a legal draw prefix from empty that defeats its actual choices. A four-board
obstruction can prune assignments only when the relevant surviving paths
actually require those comparisons in the same draw context. Alternative
surviving moves and strategies avoiding the rectangle have to be covered too.
An exact certificate could partition assignments by selected action, with
leaves containing a checked ranking contradiction or a replayed loss. Each
branch must follow the actual draw, drop and bag transitions, and the
partition must cover every assignment.

There is a finite horizon for that question in principle. A fixed policy's
shortest legal loss prefix cannot visit a live pre-draw state twice: remove
the segment between equal board-and-mask states and replay the same suffix.
The raw representation bounds the number of live states by `2^200 × 128`.
Thus failure of any fixed policy has a legal prefix of at most that many
placements, counting the losing attempt. This counting argument alone
does not exhibit a loss or make full enumeration practical.

## Bounded renewal experiment

[Tetris/ReturnSearch.bend](Tetris/ReturnSearch.bend) contains the actual Bend
search and its independent acceptance predicate. Its comment block states the
strategy. A root is an exhausted-bag board of height at most one; the first root
is empty. All completed successors must have height at most six. After every
legal current piece, the search considers only distinct exact post-clear
successors, including line count, from the piece's representative placements.
The producer stops a branch at the first low exhausted-bag state and schedules
every new leaf board as another root. A positive candidate requires all queued
roots to finish, exact replay, at most 35 placements per branch, initial entry,
leaf membership and consistent moves for repeated visible turns.

The placement beam keeps a fixed number of distinct successors separately for
each revealed piece. Its base score prefers fewer holes, lower sum of column
heights, then more cleared lines. With two to six placements left in the
episode, the score first prefers fewer empty cells in occupied rows. The
search uses this priority to propose candidates for independent replay.
Equal scores keep the original placement order. Selection stores only the top
candidates while scanning the
deduplicated list. Width zero bypasses ranking. A failed draw short circuits a
recursive node, and the checked join law preserves its exact answer. The
independent verifier still covers every legal draw of every accepted tree.

`make overnight-return SEARCH_FUEL=32 BEAM_WIDTH=4` compiles the native
[RunReturnSearch.bend](RunReturnSearch.bend) entry. The shell runner defaults
to an eight-hour wall limit, monitors the native process RSS against 6 GiB, and
defaults to the host CPU count capped at eight threads. Override it with
`BEND_SEARCH_THREADS`. Set `BEND_SEARCH_WALL_SECONDS=0` to disable the wall
cutoff and retain the RSS watchdog. It starts at `SEARCH_FUEL`, then increments
the structural budget by four after each completed UNKNOWN. Its receipt under
ignored `../artifacts/` records each started budget, terminal result, elapsed
time and sampled peak RSS. These events stream to the terminal in JSON Lines.
Each long attempt prints cumulative process CPU time and current and peak
sampled RSS every minute. This keeps long batches observable before their
search results are available.
The native entry pauses after a batch of up to four first placements per
piece. It prints the cumulative trials for that root, the candidates still
queued across open branches, and each branch's status. A branch marked
`exhausted` ran out of choices or structural fuel for this attempt. Finishing
a branch can remove queued choices without trying them. These counts do not
include moves inside subtrees and cannot estimate global work remaining.
The branch initialization and batch equivalence laws show that checkpointing
preserves the original ordered branch answer and structural fuel.
Four-thread fuel-36 pilots took 7.18/7.69 seconds before checkpoints and
7.51/7.49 seconds with checkpoints. One fuel-40 comparison took 35.28 versus
35.86 seconds and 116.03 versus 116.52 user CPU seconds. All runs reported
UNKNOWN. Fuel-40 peak RSS was 2,277,376 versus 2,359,296 bytes.
Structural fuel bounds recursion and backtracking, while the game horizon
stays five bags in Bend. Each higher fuel attempt restarts from the empty board.
A detached run can stage the compiled binary, `scripts/watch-return-search.sh`
and `scripts/return-receipt-json.awk` together in a private local directory.
The watchdog takes the binary path, source revision, initial fuel and beam width.
This lets macOS launch a background job without Desktop folder access.
A killed run,
missing answer or `UNKNOWN` leaves the exact question unresolved. The observed
RSS cap is polled, so a rapid transient allocation can exceed it between polls.

### Renewal diagnostics

`make diagnostic-return` uses the same watchdog and escalating budgets as
`make overnight-return`. Its separate native entry advances each open lane by
up to 32,768 evaluator steps between joins and reads the clock at the join.
It logs counters roughly every two seconds and at lane completion, and emits
nonempty histogram bins roughly every 30 seconds and at lane completion.

The watchdog streams version 1 JSON Lines to standard output and a saved
`.jsonl` receipt for both search targets. Each event is flushed as it is
encoded, including time and memory limit stops. The opening `json_receipt`
and `receipt` events give the JSON Lines and text paths. Each line has an
`event` field and, after the first attempt starts, `attempt_fuel`.
The `run` event carries revision and settings. Native `progress` and `diag_*`
events retain their field names, with integer counters and `null` for unavailable fuel and
beam ranks. Histogram events carry a `bins` array with `completed_bags`,
`pieces_remaining`, `reason` and `count`. The sidecar also includes attempt
starts, resource samples, process exits, stop reasons and result messages.
The watchdog also saves a text receipt that can be converted with AWK. Set
`BEND_SEARCH_OUTPUT=text` to stream only this format.

| Receipt event | What it measures |
| --- | --- |
| `diag_begin` | Fuel, beam width, bag and placement caps, slice size, and opening schedule for the attempt. |
| `diag_root` | Known, solved and pending return roots when a root begins. Pending includes the active root. |
| `diag_draws` | Open and solved first-draw lanes for the active root. The first and last observed completion times and their difference use the native clock at joins. |
| `diag_openings` | Fair schedule only. Open tasks, completed witnesses, exhausted tasks and tasks discarded after publication for each first-draw lane. |
| `diag_lane` | Remaining structural fuel at the checkpoint, cumulative entered and expanded recursive nodes, mean expansions per second, and recursive placement trials. The funnel counts generated hard drops, surviving height checks, distinct exact successors and retained beam choices. It also counts visited bag boundaries, low returns and completed placements and reports the deepest completed bag. |
| `diag_hist` | Cumulative `completed-bags/pieces-remaining/reason=count` bins for node visits, expansions, scanned turns, low returns, completed placements, structural fuel limits, horizon limits, no surviving placements, exhausted beams, failed draws and final-turn shortcuts. |
| `diag_beam` | One sampled turn per lane and root when the beam width is one through seven and an eligible turn is reached. Replays the configured width and width eight with the same bounded search budget and reports each first successful rank, or `none` when the replay found no success. |

The funnel aggregates turns whose full placement lists were generated. Compare
its adjacent stages to find
where placements are filtered, and compare `tried` with `retained` to see how many
retained choices backtracking actually needed. A `row_deficit` event skips move
generation. A `rank_skipped` event records that the last placement had no
target. The terminal probe checks exact drops without collecting or
deduplicating the full list. When the probe fails, its temporary drops are
excluded from the placement funnel. Add `rank_skipped` to `scanned_turns` to
count turns checked by move generation or the probe.
Failure reasons can overlap as a failed choice propagates up the tree.
Board and turn visits can repeat, and
low returns in discarded paths do not become discovered roots. The counters
show explored work and outstanding local obligations. The total remaining
search size is unknown.

`fuel_left` samples the active task or innermost pending continuation.
Backtracking can restore a larger budget. The value is `none` when no
fuel-bearing task remains. `low_returns` counts tried placements whose
successors reached the height-one-or-lower target at a bag boundary.
`completed_placements` includes those placements and the earlier ones whose
whole continuation solved every legal draw. Both counts include visits in
later-discarded paths. Only the independent verifier can accept a return family.

`make profile-return-lanes` records `real`, `user` and `sys` time for each
single-thread opening lane in separate receipts. The default CPU cap is
60 seconds per lane, set by `BEND_DIAG_CPU_SECONDS`. These times include
instrumentation and describe isolated lanes. The concurrent diagnostic timestamps
also include time waiting for the next join.

The offline plotter groups cumulative counters by attempt, root and opening
piece. Its overview separates fuel restarts and shows placement trials,
throughput, local returns, draw obligations, remaining fuel and the placement
funnel. Throughput uses differences between whole-root checkpoints. The
bottleneck heatmaps use the newest available histogram per lane
and root from the most recent attempt with histograms. A timed-out attempt
can have partial coverage or no histogram samples. The plotter can read a
live receipt and skips a partially written record at its end.

The target-hit plot uses whole-root checkpoints from the latest attempt.
It fits cumulative direct hits against elapsed time using a line through the
origin and a power law with exponent from 0.10 to 3.00 in steps of 0.01.
Both minimize squared error over the first 75% of the recorded elapsed time.
The remaining checkpoints report mean absolute error on the cumulative count.
The lower panel divides each interval's new hits by its placement trials, so
throughput changes can be distinguished from changes in how often a trial hits
the target. The fits describe the observed counters and do not forecast
witnesses or closure.

The timed entry has no diagnostic evaluator or counters. At fuel 72 and width
four on eight threads, a fast/diagnostic/fast trial returned UNKNOWN each time
in 2.74/10.46/2.00 wall seconds. The diagnostic process used 6.93 MB peak RSS
and wrote roughly 27 kB including the timing output. The two fast processes
used 3.33 and 3.49 MB and each wrote roughly 1.4 kB. Use fast-mode receipts for
throughput comparisons. The ordered beam selection in the diagnostic evaluator
has a checked equivalence law with the fast search, and the finite examples
compare the diagnostic and fast answers on a complete positive witness and a
fuel-limited failure. Positive candidates pass through the same Bend verifier.

The diagnostic producer scans representative rotations and columns directly.
The Bend proof equates the complete counted scan with the action-list fold,
including candidate order, generated moves and moves inside the height band.
On four threads at width eight and fuel 1,024, 240 fixed slices over seven
opening lanes took 5.17 and 5.10 wall seconds before the change and 4.29 and
3.83 after it. User CPU fell from 17.28 and 16.50 seconds to 11.21 and 11.53.
The checkpoint receipts matched byte for byte, including every histogram bin.
Fusing the last-placement transitions and delaying histogram updates also
matched the receipts, but their timing overlapped or regressed against controls.

The 60-second diagnostic pilots held width eight, four threads and fuel 1,024
fixed. At their last checkpoints near 58 seconds, the original scan had tried
95,816,294 placements and the direct scan had tried 131,709,575. Direct returns
rose from 542 to 697. Both runs reached the eighth bag and left all seven
opening draws open. The direct-scan histogram around 30 seconds recorded
47,207,414 horizon cutoffs, zero fuel cutoffs and 444 target hits at bag eight.
These pilots measure throughput and where the search spends work.

The diagnostic evaluator checks for a low exhausted-bag board before testing
the placement horizon. A return ends that path immediately at any bag boundary.
The early-boundary fixture checks the same finish for every remaining placement
budget. The other legal draws still need their own witnesses.

Four 60-second pilots at width four, four threads and fuel 1,024 compared the
baseline and three isolated changes. Nonterminal expansions per second were
607,052 for the baseline, 1,202,270 with a final-piece row-deficit check,
824,668 when skipping terminal ranking if no candidate could return, and
569,700 when caching column heights and rotation shapes. The two pruning
trials skipped terminal work without changing the comparison's expansion
unit. All four runs reached the horizon and left all seven opening draws open.

For the row check, all but at most one occupied row must clear to finish at
height one. The missing cells in those rows cannot exceed the four cells of
the final piece. A native audit enumerated canonical representative drops on
135,276 sampled final turns. The row check rejected 133,097 turns and missed
none of the 30 turns with a canonical return. A separate audit found zero
false rejections from the rank skip across 136,459 sampled final turns.
The geometry trial's fixed-slice counters and histograms matched the baseline.
The maximum-gap subtraction in the original row-deficit trial has finite audit
evidence.

The diagnostic evaluator now uses a proved conservative cell budget on the
final piece. If the board is packed, live, normalized, and within the low band,
its height `h` requires at least `h - 1` clears to reach height one. The cutoff
grants every existing cell plus four to those clears. An allowance equal to
the cost of `h - 1` clears is also insufficient. Clearing only `h - 1` rows
leaves an occupied row, which requires a surviving cell. Clearing any
additional row costs ten more cells. The six-bit column proof checks that
the native population count gives the exact physical count on this domain.

If the budget permits a scan, ranking stops when the full distinct successor
list has no target. Bend checks that the original solver returns `Missing`
for either cutoff. When neither applies, the evaluator passes the same
ordered beam onward. The combined preparation law checks the exact reference
answer, including any witness, for every beam width and dispatched fuel
budget. These shortcuts apply only with one placement left in the episode.

In the matched width-four 60-second diagnostic pilot, the proved pair
processed 1,141,713 nonterminal expansions per second versus 607,052 in the
baseline. The combined run recorded 11,868 direct returns and ended UNKNOWN.
An initial implementation with the structural cell count processed 531,340
expansions per second. The checked native count supplies the faster result.

### Search trials

The final-piece cell budget and late occupied-row score count occupied cells
directly on the ten board fields. The `return_fixed_cell_count` law equates
that result to the previous native popcount over a temporary list for every
board. The fixed-round receipts agreed exactly before and after the change.

The follow-up trials used the five-bag width-four benchmark with a height-one
target, four native threads, fuel 1024 and 60-second wall cutoffs. Rates are
from the last complete checkpoints at about 58 seconds. The existing live
search ran on the same host during measurement.

| Trial | Expansions/s | Hits/s |
| --- | ---: | ---: |
| Prior build, two controls | 1,078,720–1,093,726 | 6.56–6.57 |
| Direct ten-column count | 1,339,097 | 7.94 |
| Reject height before board validity | 1,060,643 | 6.52 |
| Extend row-gap scoring through the final bag, original count | 1,076,567 | 7.43 |
| Direct count and score from five placements remaining | 1,352,962 | 8.28 |
| Direct count and score from six placements remaining, two trials | 1,307,391–1,344,109 | 9.21–9.54 |
| Direct count and score from seven placements remaining | 1,259,898 | 8.47 |
| Direct count and score across the final two bags | 1,332,062 | 7.55 |
| Direct count and bottom-row tie-break | 1,300,225 | 7.37 |
| Direct count and split opening-rank work within each lane | 1,322,424 | 7.89 |
| Fuse score and count into one column pass with the six-placement window | 1,259,120 | 9.10 |
| Tighten the final budget with the direct count and six-placement window, two trials | 1,394,255–1,398,263 | 9.95–9.99 |

The retained combination found 579 and 582 direct hits, with roughly 7.8 MiB
peak sampled RSS. All trials ended UNKNOWN with zero solved opening draws.
The local trial files were subsequently deleted.

The five-bag optimization trials all used fair scheduling, four native
threads, beam width four, starting fuel 1024 and 60-second wall cutoffs.
Rates use the last complete checkpoints at about 58 seconds. The live search
continued on the same host during the trials.

| Trial | Expansions/s | Direct hits | Hits/s | Hits/million trials |
| --- | ---: | ---: | ---: | ---: |
| Control before | 991,041 | 102 | 1.76 | 1.77 |
| Skip unavailable draws | 1,134,766 | 110 | 1.89 | 1.66 |
| Probe terminal targets without building a list | 1,173,676 | 112 | 1.93 | 1.64 |
| Native-width arithmetic for the base score | 999,319 | 103 | 1.77 | 1.77 |
| Rank by missing cells in occupied rows late in the episode | 804,558 | 277 | 4.77 | 5.93 |
| Try the known last piece while ranking the prior move | 901,773 | 96 | 1.65 | 1.83 |
| Control after | 1,010,997 | 104 | 1.79 | 1.77 |
| Combined retained changes | 1,126,664 | 396 | 6.79 | 6.03 |

The retained combination skips unavailable draws, probes terminal targets,
and applies the late occupied-row score. The ordinary Bend checks cover
the two quiet steps removed from unavailable draws, exact final preparation,
the beam bound, and agreement of the diagnostic and timed selection.
The combined pilot recorded 967 completed placements, 7.4 MiB peak sampled
RSS, and zero solved opening draws. Every trial ended UNKNOWN.

`make fair-return` uses the diagnostic evaluator and gives each ranked
opening move its own resumable job. Each miss in the reference consumes two
fuel units before the next rank. The partition supplies that same fuel to each
job up front. Per opening draw and slice, the earliest pending job gets half
of 32,768 evaluator steps and the others divide the rest. A sole remaining
job gets the whole slice. The seven opening draws are still evaluated in
parallel. Per-job events use names such as `O.1`, with the number denoting the
rank. Opening move generation itself happens once per draw before the jobs
begin and is excluded from the per-job placement funnel. The fair pilot
disables the optional wider-beam replays at checkpoints.

The Bend laws check job seeding, exact partition of the original bounded
opening computation, and ordered publication from partial reports aligned
with the isolated job answers. A completed lower-ranked witness can appear
in the receipt while the lane waits for an earlier pending job. The tests
exercise a failed first worker and a winning second worker. The original
closure verifier still checks any positive result.

In matched 60-second trials at fuel 1024, width four, and four native threads,
fair scheduling explored all 28 opening jobs versus seven with ordered search.
Rank one received 50.1% of placement trials. At the final checkpoints, fair
search recorded 1.33 million expansions per second and 14,129 local returns.
Ordered search recorded 1.15 million and 11,975. Both runs ended UNKNOWN with
all seven opening draws still unresolved. The rates describe different
subtrees explored during the pilot.

At structural fuel 32, the native first-piece split gave the same UNKNOWN on
one and four threads: 7.32 versus 2.30 wall seconds, 6.90 versus 7.19 CPU
seconds, and 1.67 versus 2.21 MB peak RSS. This is a small-workload pilot, not
evidence of eight-bag search throughput. Removing the `node_valid` call from
the producer's hot height filter did not improve the paired four-thread timing
(baseline 2.32/2.14 seconds, candidate 2.63/2.18); the original full filter
was retained. In the original search, sorting placements by a fixed height, cleared-line and move-code
score also regressed a paired four-thread fuel-32 run: baseline 2.24/2.25
seconds, scored 4.69/4.17 seconds; all four runs returned UNKNOWN. The score
was rejected. The current beam uses bounded selection and changed the score.
Its failures say nothing about omitted moves. Branch-local backtracking still
requires the whole-family repeated-turn consistency check. The recursive AND/OR search still
repeats states and may build large return trees. Reducing that work is the next
material performance problem.

At fuel 64 on four native threads, an alternating width 0/4/4/0 comparison
took 6.29/2.12/2.12/6.15 wall seconds and 10.59/6.62/6.53/10.51 user CPU
seconds. Width four tried 28 first placements at empty versus 153 at width
zero. Both used the short circuit. Width two took 1.03 seconds at fuel 100 and
hit an eight-second pilot timeout at fuel 225. All completed pilots returned
UNKNOWN. These timings characterize search cost; they do not establish move
quality or return-family coverage.

The current scheduler dispatches all seven first-piece lanes together. It
previously joined four of them before starting the remaining three. The
checked parallel batch law equates the entire resulting checkpoint with the
serial calculation, including ordered choices and witnesses. Below the root,
draw short circuiting remains serial. Parallel evaluation at every draw could
do work a failing sibling would otherwise avoid.

At eight or more threads, the T lane can split four placements into two
parallel pairs. The second pair uses the fuel it would have after two
failures. If the first pair finds a response, it takes precedence. Bend
checks equality of the entire checkpoint, including the ordered witness and
progress count. The extra pair may do speculative work after an earlier
success. Four-thread pilots showed no split benefit, so smaller worker pools
use the original schedule. Placement generation also rejects out-of-band
successors before comparing them for duplicates. The filtering proof checks
that this order produces the same list.

An exact cache prototype measured reuse separately from scheduling. It used
direct-mapped, per-lane tables, keyed by complete pre-draw state, structural
fuel, placement budget, and beam width. It stored only completed bounded
misses for already-started nodes with at least nine fuel units. On the
seven serial opening lanes at fuel 72, width four, uncached runs took
12.90–13.36 seconds. The 1,024-, 4,096-, and 16,384-slot variants took
14.50, 14.38, and 15.20 seconds. The largest table recorded 9,974 hits
and 4,273,775 writes. A deeper T-only probe at fuel 80 took 8.29–8.58 seconds
with no cache, 9.54 seconds with 16,384 slots, and 9.53 seconds with
65,536 slots. The 65,536-slot trial had 8,707 hits against 2,465,594
writes. The cache was left out of the runner.

On eight threads at fuel 76 and width four, paired controls for the
combined scheduling and early rejection change took 6.27/6.61 seconds,
versus 4.89/4.48 seconds for the revised build. At fuel 80 one comparison
took 11.77 versus 8.30 wall seconds and 51.99 versus 45.79 user CPU seconds.
Peak RSS in that pair was 3,407,872 versus 3,424,256 bytes. The native result
and progress counts agreed. Every attempt returned UNKNOWN.

The height filter now reads the highest bit of the occupied-row union.
The low boundary check skips height work until the bag is exhausted. When
a move task has fewer than three structural fuel units, the solver skips
placement generation because the first candidate cannot reach a finishing
gate. Bend checks equivalence of each change against the reference operation.
At width four and fuel 72, the previous scheduler took 8.89–8.92 seconds at
eight threads. Dispatching seven lanes together took 5.38–5.54 seconds.
Adding the exact hot-path cuts reduced paired runs to 2.69–2.84 seconds
and 13.75–14.12 user CPU seconds, with peak RSS about 3.3 MiB. Hoisting the
piece shape out of the column loop showed no clear gain and was dropped.
In a deeper width-four, fuel-80 comparison using eight threads, the old and
new builds took 28.91 and 11.24 wall seconds, 82.66 and 50.55 user CPU
seconds, and 2,752,512 and 3,211,264 bytes peak RSS. Both returned UNKNOWN
with the same progress counts.

The active scan now generates columns directly inside its rotation loop, rather
than allocating the full reduced action list before playing each move. A Bend
law proves that this produces exactly the same ordered placement list as the
reference action-list scan for every piece and turn. At fuel 36 with four native
threads, two paired runs took 8.47/8.48 seconds for the list scan and 7.11/7.13
seconds for the direct scan; user CPU time was 28.34/28.36 versus 23.65/23.66
seconds. Both reported UNKNOWN. A separate peak-RSS sample was 2,277,376 bytes
for each, with the same two-line result. This is a roughly 16% improvement on
this bounded pilot, not a throughput claim for deep eight-bag closure. A
one-thread direct-scan run at fuel 36 also returned the same UNKNOWN in 24.23
wall seconds, with 1,671,168 bytes peak RSS; no complete candidate existed for
serial/parallel certificate comparison.

The [public ReturnSearch laws](Proofs/ReturnSearchLaws.bend) prove that acceptance entails the
existing exact return meaning, the root/edge height checks, nonempty progress,
the 35-placement cap, and the three final verifier components. The horizon
law checks that a low exhausted-bag state still finishes at zero placements
left and other states cannot continue. The laws also prove
that a positive duplicate comparison entails exact successor and line-count
equality, and that a positive board lookup entails exact list membership.
Placement coverage and uniqueness prove precisely one representative for each
complete successful result inside the height envelope. The verifier replays
each legal leaf directly against the exact starting states of the return bank.
Every root starts with an exhausted bag and height at most one. The composition
law connects verified families to the existing return-bank induction for all
finite legal draw prefixes from the actual initial state. The policy lookup law
shows one function of the visible turn reproduces each recorded choice. The
entry tree exposes the same choices from actual init and from the exhausted
empty restart because refill gives the same first draw.
`Examples/ReturnSearch.bend` checks a two-line return and rejects using the same
board with the wrong bag as the restart state. A concrete verified family and
the Rust engine bridge remain open.

## Background: why the 7-bag game on 14 columns is solved

This section explains a result of the separate Lean project, not of this Bend
project: the checkout `tetris-atlas-proofs/proofs/` (branch `tetris-proofs`),
theorem `wide_tetrisSolvableValidFor`. Paths below are relative to that
directory. It was written by worker-1 on 2026-12-10 from the Lean source and
`BRIDGES.md`; statements marked "my reading" are the writer's derivations from
the tables in the source. The director checked the theorem name and location,
the lane order `wideKind`, the hole set `wideX0`, and the statements of
`lane_nogo`, `subBag_lanes`, `subBag_five` and `mln_wide_solvable` against the
source, and nothing else.

It is here because it is the one fully solved case of the game, and it shows
what the missing object for 10 columns would look like: a strategy whose
board after each bag does not depend on the order of the pieces, certified by
an arithmetic invariant with no list of boards. The open leaves of this
project are the same question at width 10, where that lane argument is
proven not to work.

### 1. The statement

`wide_tetrisSolvableValidFor : TetrisSolvableValidFor wideCfg14`
(`Proofs/Bridges/WideBoardEmpty.lean`).

- **Board:** `wideCfg14`, 14 columns by 20 rows (`WideBoard.lean`). A board is lost when any
  cell reaches row 20 (`Board.isLost`, `Proofs/Model/Board.lean`).
- **Pieces and randomiser:** the seven tetrominoes and the 7-bag. The bag is the set of kinds not
  yet drawn; drawing removes a kind and refills to all seven when empty (`Bag.draw`,
  `Proofs/Model/Bag.lean`). A legal sequence draws only kinds still in the bag
  (`LegalSequence`, `Proofs/Safety/Adversarial.lean`).
- **Moves:** hard drops only. A placement is a kind, a rotation and a column; the piece falls
  straight down, then full rows clear (`Placement.applyStep`, `Proofs/Model/Placement.lean`).
- **Information:** a `Solver` is a function `GameState → Piece → Placement`. It sees the
  board, the remaining bag and the current piece. There are no previews and no hold.
- **Start:** `GameState.init`, the empty board with a full bag.
- **Solvable:** `TetrisSolvableValidFor cfg` means some solver plays only valid placements of the
  announced piece and never loses against any legal sequence (`SolvesTetrisValid`).
  `tetrisSolvableValidFor_iff_init_safe` (`Proofs/Safety/SafeSet.lean`) shows this is equivalent
  to `GameState.init ∈ safe cfg`. Here `safe` is the greatest fixed point of "not lost, and every
  piece in the bag has a valid move back into the set".

### 2. The layout

A **lane** is a column pair `2k, 2k+1`. Lane `k` serves exactly one kind (`wideKind`):

```
column: 0  1 | 2  3 | 4  5 | 6  7 | 8  9 | 10 11 | 12 13
lane:    0   |  1   |  2   |  3   |  4   |   5   |   6
kind:    O   |  I   |  L   |  J   |  S   |   Z   |   T
```

Every placement stays inside its kind's lane and is upright or square. It is **flush**: it leaves
no empty cell between the old and the new top of any column (`Flush`,
`Proofs/Bridges/TropicalProjective.lean`). The lane move lemmas are `wideO`, `wideIl`, `wideIr`,
`wideL1`, `wideL3`, `wideJ1`, `wideJ3`, `wideS`, `wideZ`, `wideT1` and `wideT3`.

### 3. Each kind in its lane

Bags come in pairs. The **phase** `s` is 0 in the first bag of a pair and 1 in the second. A
kind's move depends only on the phase (table `wideLR`, lemma `wide_move`). Each lane condition
below is a requirement on (left height, right height):

| kind | phase 0 | phase 1 | lane rise (left, right) |
|---|---|---|---|
| O | square, needs a level lane | same | (+2, +2), (+2, +2) |
| I | upright in the left column | upright in the right column | (+4, 0), (0, +4) |
| L | rotation 1, needs a level lane | rotation 3, needs left = right + 2 | (+3, +1), (+1, +3) |
| J | rotation 3, needs a level lane | rotation 1, needs right = left + 2 | (+1, +3), (+3, +1) |
| S | rotation 1, needs left = right + 1 | same | (+2, +2), (+2, +2) |
| Z | rotation 1, needs right = left + 1 | same | (+2, +2), (+2, +2) |
| T | rotation 1, needs left = right + 1 | rotation 3, needs right = left + 1 | (+1, +3), (+3, +1) |

The pictures show each lane from the empty board, after bag 1 and after bag 2, with clears
ignored. A clear deletes the same row from every lane at once. I drew them from the cell lists
`shapeUp_lane*` (`SubBag.lean`, `SubBagSchedules.lean`). Bottom row at the bottom, `#` filled,
`.` empty.

```
      O          I          L          J
row  b1 b2     b1 b2      b1 b2      b1 b2
 3   .. ##     #. ##      .. ##      .. ##
 2   .. ##     #. ##      #. ##      .# ##
 1   ## ##     #. ##      #. ##      .# ##
 0   ## ##     #. ##      ## ##      ## ##

      S          Z          T
row  b1 b2     b1 b2      b1 b2
 4   .. #.     .. .#      .. #.
 3   .. ##     .. ##      .. ##
 2   #. ##     .# ##      .# ##
 1   ## ##     ## ##      ## ##
 0   .# .#     #. #.      .# .#
```

O, I, L and J end each pair of bags level. L and J build a 4 x 2 block from two interlocking
pieces. I fills one column per bag.

S, Z and T need an odd lane difference, and an empty lane has difference 0. So the first S, Z
and T cannot be flush. Each one buries one cell in row 0: `(8,0)`, `(11,0)` and `(12,0)`, the
set `wideX0`. After that, S keeps its lane at left = right + 1, Z keeps it at right = left + 1,
and T flips between the two.

The proof does not treat the empty board as holey. It writes the empty board as a **virtual
profile** `wideH0` (S lane (1,0), Z lane (0,1), T lane (1,0), all other lanes 0) minus the
three holes (`wideFloor_init`). Every move is flush on the virtual profile. Two lemmas make that
the real move:

- `wfloor_dropOffset_eq`: the real hard-drop height equals the virtual one when the piece raises
  some column that has no hole. `wide_tab_used` checks that every move does this.
- `wfloor_clear`: row 0 is never full, so it never clears. Rows 1 to (minimum − 1) of the
  virtual profile are full, and clearing them lowers the virtual profile by that amount.

The holes therefore act as a permanent floor that never needs to clear. They need not even stay
covered. The doc comment notes that a clear can expose the T hole and the next T covers it again.
This case is not formalised and not needed.

### 4. Why bag order does not matter, and why rows fill

Lane `k`'s heights depend only on how many kind-`k` pieces have landed. That number is the phase
plus one if kind `k` has already been drawn in this bag (`wideCnt`). The invariant `WideR q f`
says that the profile equals `wideProf s q` plus a constant. Here `q` is the set of kinds still
in the bag.

That is the key point. The board depends on which kinds have been drawn, not on their order.
Pieces never leave their lane, and a flush move reads only its own lane's two columns. A clear
lowers every column by the same amount, which only changes the constant. So the reply to a piece
never depends on the other pieces of the bag.

Cell counts:

- Each bag puts one piece, 4 cells, in every lane: 28 cells in all.
- A row holds 14 cells, so each bag adds exactly 2 rows of material, 2 per column on average.
- Over two bags every column rises by exactly 4 (`wide_tab_wrap`).
- Within a pair, the profile stays between 0 and 5 above its base (`wide_tab_bounds`).

No lane runs ahead of the others, and rows complete across all 14 columns.

### 5. The cycle and the certificate

The cycle is 2 bags (14 pieces) long. My reading of the boundary boards, from `wideLR` and the
clear rule:

- After bag 1 from the empty board, the profile is `wideLR(·,·,1)`. Column 3 is still empty, so
  no row has cleared.
- After bag 2, and after every later second bag of a pair, the board is `B0`.
- After every later first bag of a pair, the board is `B1`.

```
B0 (phase-0 boundary)          B1 (phase-1 boundary)
                               row 4  ..#...........
                               row 3  ..#.#..##..#.#
                               row 2  ###.#..#######
row 1  ........#..##.          row 1  ###.##########
row 0  ########.##..#          row 0  ########.##..#
```

My reading of the timing: no row clears in the first bag of a pair, because column 3 (the I
lane's right column) stays at the minimum. In the second bag, four rows clear once the I fills
column 3.

The invariant bounds the virtual height by 6: the minimum is at most 1 and the spread at most 5
(doc comment "W ≤ 6 always"). `subBag_lanes` needs only 6 rows. My reading: 6 is reached when T
or S comes before I in the second bag of a pair.

The certificate is a `FloorCert` (`WideBoardEmpty.lean`) with predicate `WideP q W`. It holds
when `q` is nonempty, `WideR q W` holds, `W ≥ 1` on the three hole columns and `min W ≤ 1`.
There are three obligations:

- `wideP_init`: holds at the empty board.
- `wideP_height`: `W ≤ 20`.
- `wideP_step`: every piece in the bag has a valid placement whose result again satisfies
  `WideP`.

A bag refill moves the phase from `s` to `s + 1 mod 2`, and the constant gains 4 on the wrap
(the refill branch of `wide_step`). So one statement covers every prefix of every bag order.

`FloorCert.safe` takes the set of states satisfying the predicate, which is closed under the
safe-move operator. By the greatest-fixed-point property (`safe_greatest`) that set lies in the
safe set, which gives `wide_empty_arena`. Then `wide_init_safe` carries this to the library's
`safe` (`tetrisArena_safe`, `safe_of_altSim`), and `tetrisSolvableValidFor_iff_init_safe` turns
it into a solver. There is no enumeration of boards: the certificate is an arithmetic invariant
checked by `decide` and `omega`.

A version from a prepared hole-free board is `wide_full_bag_safe` (`WideBoard.lean`).

### 6. Why it does not carry to 10 columns

There are seven kinds and five lanes. A 7-bag puts 28 cells on 10 columns, which is 2.8 per
column per bag, not the 2 that seven two-column lanes give (`WideBoard.lean` doc). Two kinds must
share a lane, and then their order inside the bag matters.

Parity makes this worse. An in-lane piece puts `a + b = 4` cells in the lane's two columns, so
the lane difference changes by an even amount. Upright flush O, L and J need an even difference,
S, Z and T need an odd one, and I fits either. So these two classes cannot share a lane without a
parity change (`SubBagSchedules.lean`, "Target C"). A fixed split into `e` even lanes and `5 − e`
odd lanes would need 16/(2e) = 12/(2(5 − e)), so `e = 20/7`. That argument is informal there.

Proven:

- **`lane_nogo`** (`LaneNoGo.lean`): on 10 x 20, any play of valid flush placements, each inside
  one aligned lane, against a legal 7-bag sequence from any hole-free start, is lost within 847
  placements (121 bags). `lane_nogo_any_bag` proves the same from any bag state, within 854.
- **`LaneParity.lean`**: with holes allowed, in-lane play from the empty board keeps every lane's
  cell count even (`lane_count_even_play`). A flush S, Z or T needs an odd number of holes in its
  lane (`lane_hole_parity`, `lane_first_stz_not_clean`).
- **`bfu_not_solvable`**: the bags-{S, Z} game on 10 columns is lost for every play.
  **`bdi_dichotomy`**: on width `2n`, {S, Z} is survivable iff `n` is even.

According to the sources, a 10-column solution needs the following (`BRIDGES.md` §4 and Open
item 0):

- It must change lane parities again and again, either by burying a cell and exposing it later
  (parking, buried clears) or by placements that straddle two lanes.
- Its strategy must branch on bag order.
- `lwa_tetris_of_cert` (`LaneWordsAll.lean`) would turn a five-lane word certificate into
  `TetrisSolvableValid`. No such certificate is known.
- A computation outside Lean (`lwsolve.rs`) found in-lane 7-kind play lost at caps H = 7,
  HP = 2. The sources read this as "very likely has to place pieces across lane boundaries".

### 7. What generalises

The lane tables are generic: `olkLR`, indexed by kind (`OneLanePerKind.lean`). The theorems are
about the sub-bag game for a kind set `A`, in which every bag is exactly the kinds of `A`:

| theorem | file | statement |
|---|---|---|
| `subBag_lanes` | `OneLanePerKind.lean` | any `A`, width `2·|A|`, ≥ 6 rows, from empty |
| `subBag_five` | same | any 5 kinds on 10 x 20 |
| `mln_lanes` | `MultiLane.lean` | any `A`, width `2·m·|A|`, ≥ 6 rows; `m` copies served round-robin, one copy per bag |
| `mln_single` | same | any single kind on 10 x 20 |
| `mln_SZ_even` | same | {S, Z} on width `4m` |
| `mln_wide_solvable` | same | full 7-bag on width `14m`, ≥ 6 rows (library predicate) |
| `bur_wide_solvable` | `BurgielLanes.lean` | 14 columns, any height ≥ 6 |

Widths covered for a set of `n` kinds are the multiples of `2n`: every even width for one kind,
multiples of 4 for two kinds, and so on up to multiples of 14 for seven. Holes appear only in the
S, Z and T lanes (`olkX`).

### What I did not verify

- I did not build anything or check axioms. The "green, base axioms" status is from `BRIDGES.md`.
- I did not read the proof bodies of `LaneNoGo`, `LaneParity`, `OneLanePerKind`, `MultiLane`,
  `LaneWords*` or `BurgielLanes` beyond their statements and doc comments.
- I worked out the boundary boards `B0` and `B1`, the clear timing, and the claim that height 6
  is reached by hand. No Lean theorem states them.
- I did not check the `lwsolve.rs` results.
- I relied on the rotation numbering as named in the Lean, and drew the pictures from the cell
  lists.
