# How we found the seven-bag solution

**The key was to make the end of every bag a valid starting point for the
next one.** We found a family of 4,628,646 boards that includes the empty
board. From any member, one strategy plays all seven pieces safely in
whatever order they arrive and finishes inside the family. We call this
property *closure*.

Rust and native Bend independently replayed the full strategy. The Bend
proof kernel has checked the general argument, the concrete opening and
one later start. [What remains to prove](#what-remains-to-prove) explains
the gap between those checks and an end-to-end formal theorem.

Open the [illustrated proof](figures/index.html) locally to switch between
two real endings of the same opening. The guide also prints as three pages.
For a concrete example, [follow one bag](#5-follow-an-actual-bag-from-the-saved-strategy).
For the reasoning, start with the [earlier proofs](#2-use-what-we-already-knew-about-bag-boundaries)
and follow the search through to the [infinite-play argument](#7-explain-why-the-argument-has-no-time-limit).

## 1. State the game before looking for a strategy

We start on an empty board with 10 columns and 20 playable rows. Each bag
contains one each of I, J, L, O, S, T and Z. The player sees the current
piece, can track which kinds remain, and chooses a rotation and column for
a hard drop. There is no hold or preview. The game clears completed rows
before testing for loss. See [the Rust engine](../../crates/tetris-game/src/tetris.rs)
and [the Bend game](../Tetris/Game.bend).

We gave the opponent the strongest choice allowed by those rules. After
seeing our move, it can pick **any** piece left in the bag. When the bag
runs out, all seven choices become available again. This covers shuffled
bags as well as an opponent actively trying to make us lose.

The order of decisions matters. Suppose we have a successful replay for
each of the 5,040 orders of the first bag. If two orders start with L but
the replays require different first moves, we have used information the
player cannot see. We needed **one branching strategy** whose decisions
agree until the observed pieces differ.

![The seven possible first drops and six possible replies after L. All 720 orders beginning with L share one first drop.](figures/one-bag.svg)

## 2. Use what we already knew about bag boundaries

Three earlier results explain the search target.

**Counting cells ruled out a simple reset.** A bag adds 28 cells.
Each cleared row removes 10. After a bag with `c` clears, the population
changes by `28 − 10c`. Starting from empty, the possible population modulo
10 therefore follows a fixed cycle.

```text
Bags played        0    1    2    3    4    5
Cells modulo 10    0 →  8 →  6 →  4 →  2 →  0
```

Returning to empty after one bag is impossible. Even returning to the
same *number* of cells requires a multiple of five bags, with 14 clears
per five bags. The [return-period proof](../Proofs/BoundaryReturnPeriod.bend)
gives this necessary condition. It leaves the shape of the board open.
Allowing several endpoints lets us cover all five stages of the cycle.

**A good opening still needs a continuation.** The earlier
[five-lane opening](../Proofs/ChainLink0.bend) handled all 5,040 orders
and reached just two boards, each with 18 cells and two holes.
[The original proof](../Proofs/InfinitePlay.bend) still needed later
board families and a proof of every handoff, including the return.
A later [one-bag check](../STATUS.md#checks-and-limitations) found that
neither old endpoint could force entry into the family we eventually
found in a single bag. Longer entries remain possible. The successful
strategy includes empty in the family and chooses its own opening.

**A return theorem told us exactly what to search for.**
[`boundary_family_plays_forever`](../Proofs/BoundaryFamily.bend) proves
that safe entry and a winning bag from every covered board suffice for
indefinite play.
[FamilyEntry](../Proofs/FamilyEntry.bend) handles entry when empty is
already covered. Its `fresh_bag` lemma explains a small implementation
detail. The engine records an exhausted bag as mask 0 and refills on the
next draw. That draw offers the same choices as a full bag, mask 127.
[`invariant_plays_forever`](../Proofs/Invariant.bend) lets us describe
membership with any Boolean test that admits empty and survives a bag.
We could discover the set in one representation and verify it in another.

## 3. Turn the theorem into a finite test

Call the proposed family `K`. Inside a bag, keep the exact board `B`,
including cavities, and the set `R` of pieces still to draw. For valid
states the following is the one-bag case of [`wins`](../Tetris/BoundaryFamily.bend).

```text
can_finish(B, R, K):
    if R is empty:
        return B belongs to K

    for each piece p in R:
        find one legal hard drop a for p such that
            playing a on B survives after clearing rows and
            can_finish(resulting board, R without p, K) is true
        if no such a exists:
            return false
        keep a for this position and this reveal
    return true
```

The opponent gets every branch. We need only one good placement on each
branch. Each call consumes a piece, so the recursion stops after at most
seven placements. We test membership **before** refilling. Every
intermediate move must survive the actual 20-row game.

An early attempt grew a collection forward from empty. In
[one run](../STATUS.md#first-search-for-a-closed-boundary-family) we found
one-bag strategies for 9,854 starts, with 1,543,768 still pending. Requiring
returns to the solved starts alone reduced 9,854 to two, then zero. That
showed a gap in the collection. It told us little about the pending boards.

We reversed the search. Begin with an entire candidate universe `U` and
remove boards that cannot force a return to what is left.

```text
K = U
repeat:
    next = { B in K where can_finish(B, full bag, K) }
    if next equals K:
        return K
    K = next
```

Why is deletion sound? Imagine a genuinely closed family `C` inside `K`.
Every strategy that returns to `C` also returns to `K`. No member of `C`
can be the first one deleted. Each changing round removes at least one
board from a finite set, so exact pruning eventually leaves the largest
closed subset of the chosen universe. For survival, **any** closed subset
containing empty suffices. We call the set a *fixed point* when another
pass changes nothing. A board removed here might still win with
endpoints outside this universe.

## 4. Find a universe that fits in memory and still closes

The [viability plan](../REFERENCE.md#research-plan-for-symbolic-viability)
asked how much geometry we could discard. Three results helped decide
where to compress.

- **Inside the bag, retain the cells.** Under a height-seven cap,
  [a short description of the top of the board](../Proofs/ViabilityRoof.bend)
  decides whether a single drop fits. But [two reachable boards](../Examples/ViabilityHorizon.bend)
  had the same skyline, population, row deficits, two extra flags and
  remaining O and T. Both could play the next piece. Only one could
  handle both orders of the next two pieces under that cap. This ruled
  out using those features alone to identify interchangeable positions.
- **Check the method on a smaller game.** With O, I, S, L and J and a
  four-row cap, the [symbolic search](../STATUS.md#from-a-safe-set-to-a-closed-family-five-kinds-calibration)
  found 582,129 safe boards. We extracted a closed family of 796 and
  independently confirmed it in Bend.
- **Compress the boundaries.** Even with only two rows at refills and six
  during play, a [seven-kind decision diagram](../STATUS.md#limiting-only-the-bag-boundary-boards-is-too-heavy-for-the-diagrams)
  ran out of the allotted memory. The search switched to testing concrete
  starting boards one at a time, using a compact index for membership.

One [six-piece trial without O](../STATUS.md#six-kinds-without-o-close-on-hole-free-boards-up-to-height-3)
closed on 221,514 boards with solid columns no higher than three at
refills. Adding O emptied that universe. We kept all seven pieces and
raised the boundary height, still allowing the full 20 rows during play.

The successful restriction was **solid columns of height at most six
between bags**. A board at a refill is then ten numbers from 0 through 6.
At least one must be zero or the bottom row would already have cleared.
The population stays even because each placement adds four cells and
each clear removes ten.

| Count the candidate boards | Number |
| --- | ---: |
| Ten independent heights, `7^10` | 282,475,249 |
| Keep even sums, `(7^10 + 1) / 2` | 141,237,625 |
| Subtract even sums with every column positive, `6^10 / 2` | 30,233,088 |
| Starting universe | **111,004,537** |

The extra one in the even-sum formula comes from four even and three odd
height choices. Across ten columns, the difference between even and odd
totals is `(4 − 3)^10 = 1`.

In [the search code](../search-c/symbolic.c), `prune_mode` used the heights
as a base-seven index with four bits of bookkeeping per index. The one-bag
search, `pdecide_h`, generated moves on demand, tried difficult reveals
early and stopped at the first winning move for each reveal.

There was no fixed opening plan. Each starting board began with no
suggested moves. To order the placements it still needed to explore,
the search tried a suggestion from another winning branch first when
available. Otherwise it tried lower values of `ptscore` first.

```text
score = 32 × occupied cells + 64 × holes
      + 2 × sum of adjacent column height differences + maximum height
```

The differences are absolute. This score only decides what to try next.
Even the best-scoring placement can fail if **one** remaining draw has
no good reply. The search then tries another placement for the current
piece. On the last draw it can test the landing directly. The saved
strategy keeps one successful reply per draw, so it neither ranks all
the winning moves nor tells us which choices were forced.

A covered hole gives a useful rejection test. A hard drop cannot reach it
through the cells above it. To finish with solid columns, every row
containing such a blocker must clear. If the missing cells in those
distinct rows exceed the cells left to place, that branch cannot work.

The height-four search emptied after nine rounds. At height five the
last 455 boards disappeared on round 28. The
[height-six run](../STATUS.md#a-closed-family-for-the-seven-kinds-4628646-hole-free-boards-up-to-height-6)
on December 14, 2026 was different.

| Stage of the recorded search | Boards remaining |
| --- | ---: |
| First pass | 17,202,197 |
| Pass 2 | 9,133,987 |
| Pass 5 | 5,284,611 |
| Pass 10 | 4,692,291 |
| Pass 14 | 4,636,434 |
| After 18 more passes on the surviving list | **4,628,646** |

From pass two, removals could take effect immediately, so pass numbers
cannot be read as guaranteed numbers of bags. In the final phase we kept
a strategy while all its endpoints remained and recomputed it when one
disappeared. The last two passes removed two boards and then zero.
**Empty was still present.** An older version of the search without the
newer shortcuts also removed zero boards in a fresh pass. The search log
records this as `PRUNE_FIXED_POINT live=4628646 root=in H=20 K=127`.
Here `H` is the in-game height and `K=127` is the tool's full piece mask.

## 5. Follow an actual bag from the saved strategy

To try any of the 5,040 orders, open `artifacts/verification/figures/opening.html`
from the repository root or `evidence/opening.html` inside the extracted
[checker archive](../STATUS.md#verified-streaming-checker). The viewer
uses the saved responses and works offline. Undo a draw to compare branches.

These are the seven first replies in the empty-board record in `000.bin`.
Columns start at zero on the left. Rotations use the
[Bend game](../Tetris/Game.bend) names.

| First draw | I | J | L | O | S | T | Z |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Rotation | R0 | R90 | R0 | R0 | R0 | R180 | R0 |
| Column | 1 | 8 | 5 | 8 | 7 | 0 | 0 |

The first I illustrates the difference between the score and the policy.
On an empty board a horizontal I in column zero scores 131. The saved
move in column one scores 133. Both use four cells, have no holes and
reach height one, but the second has one more change in surface height.
The record proves that column one works. It says nothing about whether
column zero could also work.

We can exhibit another winning first move without searching. Empty is
its own reflection. Mirror the whole strategy and the first I covers
columns five through eight instead of one through four. Both openings
work. To use the second one, keep following the reflected replies,
including the exchanges of J with L and S with Z, until the next refill.

For example, L then O and O then L use the same placements. They reach
the same board with the same five pieces left and can share every later
reply. I then S and S then I leave the same pieces but different boards.
They need separate entries. Reading the first row of choices again on
every draw would lose that distinction.

Follow one path through the record. Add the values of the remaining
pieces to read the last column.
The values are O = 1, I = 2, S = 4, Z = 8, T = 16, L = 32 and J = 64.

| Reveal | Rotation | Column | Rows cleared | Mask left |
| --- | --- | ---: | ---: | ---: |
| L | R0 | 5 | 0 | 95 |
| O | R0 | 8 | 0 | 94 |
| I | R90 | 4 | 0 | 92 |
| Z | R0 | 0 | 0 | 84 |
| J | R90 | 5 | 0 | 20 |
| T | R90 | 2 | 1 | 4 |
| S | R0 | 1 | 0 | 0 |

```text
    After L O I Z J     After T and clear   After S, bag empty
    0123456789          0123456789          0123456789
4   ....#.#...          ..........          ..........
3   ....#.#...          ....#.#...          ..###.#...
2   ##..######          ...##.#...          .####.#...
1   .##.######          .#########          .#########
```

After J, column zero has an empty cell beneath a block. Row two lacks
only columns two and three. Mask 20 means the opponent has two choices
left, T and S.

- **T first.** The move in the table completes row two, removing the
  blocker. S then finishes on column masks `[0,3,7,7,7,1,7,1,1,1]`.
- **S first.** The same five moves lead here. S at R90 in column two
  clears that row, then T at R90 in column two finishes on
  `[0,1,7,15,7,1,7,1,1,1]`.

Bit zero of each column mask is the floor. Both landings are solid boards
with 18 cells in the family. Requiring solid columns on every turn would
have discarded the common prefix before either repair.

Across all 5,040 first bags, **2,887 orders** create a temporary hole
and **100** reach height seven after a move and any line clears. Those
counts overlap. For example, `J L Z O S I` leaves a hole in column zero and
reaches row seven in column eight. Only T remains. R0 in column two
clears the second row, removing the blocker and lowering the tallest
column to six. Every order finishes on a solid board in the family.

The T-first landing is also the later start in the
[two-record kernel example](../REFERENCE.md#check-a-pair-of-starts-and-the-family-reduction).
It occurs in 437 of the 5,040 opening orders. Its record in `007.bin`
covers the next 5,040 orders and ends on 79 distinct boards. For example,
`I J L O S T Z` clears four rows in total, leaving six cells. This is a
real handoff between two records. The full replay applies the same test
across the whole family.

## 6. Turn the discovered set into a strategy anyone can check

A file of boards says where to land. We still needed the moves that get
there. An [independent C verifier](../search-c/verify_family.c) first
checked every start directly in [93 chunks](../STATUS.md#the-seven-kind-family-verified-in-full-by-a-second-program-worker-3).
For the portable certificate we froze the list and
[generated the moves again](../scripts/family-certificate.sh) against the
final target, this time using reflection. The resulting 47 chunks can be
checked independently of the discovery algorithm.

1. **Store one start per mirror pair.** Reverse the columns, exchange J
   with L and S with Z, and reflect the move. I, O and T keep their kinds.
   The [reflection proof](../Proofs/MirrorLayers.bend) transports the win
   when the landing test accepts either orientation. With 664 self-mirrors,
   `(4,628,646 + 664) / 2 = 2,314,655` records suffice.
2. **Share continuations.** Within a record, two histories reaching the
   exact same board, remaining bag and depth can share all later moves.
   The empty start needs 2,031 positions and 4,015 selected moves for
   5,040 orders and 502 distinct landings. The
   [stream format](../scripts/family-bundle/README.md#read-the-strategy)
   uses one byte per move. Depth-first traversal visits the available
   draws in I, J, L, O, S, T, Z order. Each branch finishes before the
   next sibling consumes a byte. The decoder can therefore infer the
   piece for each branch. During play the actual draw selects the branch.
3. **Replay every branch.** [Rust](../Examples/ReplayFamily.rs) runs the
   canonical placement operation on each edge and its reflection.
   [Native Bend](../Tetris/FamilyStream.bend) decodes and plays the moves
   independently. For every reveal, check legality, survival and bag
   consumption. At depth seven require membership in the frozen family.
4. **Check coverage globally.** For every board the landing test accepts,
   there must be a checked record starting there or at its reflection.
   Otherwise a valid last move could hand off to a missing record. The
   [coverage scan](../Tetris/FamilyCoverage.bend) checked all `7^10` keys.
   The [combined check](../Tetris/FamilyCertificate.bend) also requires
   the empty start.

The proof needs every possible landing to have a continuation. It does
not require every stored board to be reachable from empty. We can check
each record independently because the global coverage test connects the
last move of one record to the first move of another.

We also [followed the saved moves from empty](../STATUS.md#reachability-under-the-saved-moves).
Depth-first and breadth-first traversals agreed on 4,541,640 reachable
starts. The remaining 87,006 boards still passed the full replay.
The longest shortest path to a new start was ten bags. That measures
how quickly the set of possible boards fills up, with no limit on how
long play can continue.

The original replay and the [verified streaming checker](../STATUS.md#verified-streaming-checker)
gave the same results. All 47 chunk receipts agreed on counts and a digest
of post-clear boards, bag masks and line counts. Rust checked both
orientations of 6,119,978,143 stored moves. The branching strategy covers
`4,628,646 × 5,040 = 23,328,375,840` board and order pairs. The checker
also rejected a stream collection with a missing representative.

## 7. Explain why the argument has no time limit

![Every bag returns to a checked start. One landing and its reflection show how 2,314,655 records cover 4,628,646 boards.](figures/closure.svg)

Pick any finite number of draws `n`. Write `n = 7q + r` with `0 ≤ r < 7`.

- **Start.** Empty belongs to the family.
- **Repeat.** From a family board, the record survives every reveal and
  returns to the family. By induction this works for `q` complete bags.
- **Finish the prefix.** The first `r` moves of the next record are safe
  because each intermediate placement was checked.

The same strategy works for every `n`. A loss at any time would have a
finite first losing draw, contradicting that argument. This is why the
guarantee covers every legal shuffled or adversarial bag sequence when
we follow the strategy.

### Where FirstLossSeries fits

[FirstLossSeries](../Proofs/FirstLossSeries.bend) gave us another way to
state the goal. At offset `n`, count legal draw prefixes whose first loss
under a fixed rule occurs on draw `n + 1`. Universal survival is equivalent
to every count being zero. An early idea was to prove a short recurrence
and check enough initial zeros. The return argument instead supplies a
reason for **all** counts to vanish.

The saved records may remember the start of the bag. To get a single
[fixed rule](../Proofs/FamilyPolicy.bend), take the first legal surviving
placement for which `can_finish` still holds with the pieces left. This
can require searching the rest of the bag. It uses only the board, current
piece and remaining bag and may choose a different winning move from
the recorded one. [`mirrored_streams_zero`](../Proofs/FamilyPolicyCertificate.bend)
derives zero first-loss counts for that rule from the same certificate
premise as the infinite-play theorem.

## What the checker proves

**Closure** describes the strategy. Every bag ends at a covered start.
**Soundness** describes the checker. Whenever it accepts, the promised
survival guarantee follows. We can establish soundness without showing
that the checker accepts every possible winning strategy.

![The Bend kernel proves that a full verdict implies infinite play. Native code executes the checker on the saved witness.](figures/soundness.svg)

The [streaming verifier](../Tetris/FamilyVerifier.bend) separates the
mathematical decision from reading files. Its [proof](../Proofs/FamilyVerifier.bend)
shows that streaming preserves both the inventory and the game evidence.
A full verdict requires the inventory to finish and the original game test
to pass. `certificate_sound` then gives infinite play from empty.
`certificate_zero` shows that every first-loss count is zero for one fixed rule.
The [protocol proofs](../Proofs/FamilyNotices.bend) explain why a single
file receipt, malformed frame or early error cannot yield a full verdict.
The [reader proof](../Proofs/FamilyReader.bend) starts one step earlier,
with the contents of each file. It proves that following the checker's
requests for more data, another file or an immediate stop gives exactly
the same answer as checking the decoded frames together.
The [replay command](../REFERENCE.md#run-the-verified-checker) checks
these implications once, then evaluates the witness with native code.

## What remains to prove

The concrete replay relies on file I/O, the driver, compiler and runtime.
For a self-contained BendTT proof, either of the following routes still
needs evidence for the concrete family.

- **Replay the pure data.** [`mirrored_streams_play_forever`](../Proofs/FamilyCertificate.bend)
  assumes the Bend function `Cert.test` returns true on the records and
  landing set with seven draws and ten columns. It combines
  [soundness of one record](../Proofs/FamilyStream.bend) with
  [coverage of all landings](../Proofs/FamilyCoverage.bend).
  The resulting handoffs feed `mirrored_layers_play_forever`, which
  invokes the earlier `boundary_family_plays_forever` theorem.
  The kernel still needs a proof that the entire witness passes the test.
- **Join checked records in groups.** The kernel checked the
  [literal opening](../REFERENCE.md#isolating-the-first-bag) against a
  177,012-node membership diagram. [FamilyReturn](../Proofs/FamilyReturn.bend)
  shows that after entry, either infinite play is possible or some
  admitted board cannot force a return in one bag.
  [FamilyRepresentative](../Proofs/FamilyRepresentative.bend)
  moves any such failure to the representative side of a mirror pair.
  [FamilyShardCover](../Proofs/FamilyShardCover.bend)
  splits this into two obligations on the same collection of starts.
  `Ready` proves each stored start wins back into the **full** family.
  `Covers` proves every admitted representative has a stored start on
  one side of its mirror pair. The two-record example checks the join.
  The full collection still needs both proofs.

Either route would close the Bend argument. A general proof that the Bend
game agrees with the Rust engine is a separate obligation. Rust replay
directly checked the selected strategy in the engine. See the
[obligation tree](../OBLIGATIONS.md#obligation-tree) for current status.

## Inspect or reproduce the result

To retrace the development in Git, use `git show <revision>` with these
milestones. The earlier commits record what was known at the time.

| Date in 2026 | Revision | What changed |
| --- | --- | --- |
| Dec 9 | `19d87dc7` | The return problem and the cell-count constraint |
| Dec 10 | `b8895719`, `97cadcfc`, `5fed5c0c` | Closure, entry from empty and the Boolean invariant |
| Dec 12 | `cdbd4c90` | Exact pruning of an explicit collection of boards |
| Dec 14 | `43d13e38` | The first closed seven-piece family containing empty |
| Dec 15 | `a861f101`, `fe5255ff` | Independent verification, the portable strategy and proof assembly |

The [evidence index](../STATUS.md#evidence-and-reproduction) identifies
the frozen list, the 47 streams, the receipts and the portable ZIP.
The search and the certificate use the same family file, with SHA-256
`c2b7e0569bb72d520e01be95c4cd07aedf995ba751f7dfe50412e9c8a10a3aad`.

From `proofs-bend/` in the worktree holding the saved artifacts, check
the ZIP against its sidecar and validate its contents.

```sh
(cd ../artifacts/certificate && shasum -a 256 -c tetris-atlas-7bag-v1.zip.sha256)
python3 -I -B scripts/family-bundle/bundle.py check ../artifacts/certificate/tetris-atlas-7bag-v1.zip
```

These are integrity checks. To check the moves, follow the
[archive instructions](../scripts/family-bundle/README.md#rebuild-and-verify)
or [replay the local streams](../REFERENCE.md#reproduce-the-replay).
Neither requires repeating the discovery search.
