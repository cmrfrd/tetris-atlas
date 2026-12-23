# How the seven-bag family was computed, stored and checked

This note explains the mechanics behind the 4,628,646-board result, for scripting.
Every number is cited to the file it came from. Where a figure is my own arithmetic
or reading of the code, it is marked **(derived)** or **(inference)**.

**Status, stated once and not to be overstated.** The Bend kernel proves the
implication "the checker accepts the family and the strategy files, therefore play
never ends". Whether the checker accepts the real files was established by running
native programs (Rust and compiled Bend), not by a kernel proof. A general proof
that the Bend game and the Rust engine agree is open. This is a checked computation
plus a proved implication. It is not a finished formal theorem
(`OBLIGATIONS.md:236-247`, `scripts/family-bundle/README.md:8-12`).

**Citations.** Paths are relative to
`tetris-proofs-bend/proofs-bend/` (branch
`feat/tetris-proofs-bend`, read at commit `3c99fe82`). `symbolic.c` means
`search-c/symbolic.c`. "Logs" are the three run logs in
`tetris-proofs-bend/artifacts/director/symbolic/p/`:
`sky6e.log`, `sky6e-r14.log` and `sky6e-confirm.log`.

## 1. The reduction: from "forever" to "one bag"

The game is a 10 × 20 board, hard drops only, no hold, no preview. Each bag holds
one each of I, J, L, O, S, T, Z. Full rows clear before the loss test
(`solution/README.md:22-27`; in code, `symbolic.c:234-245` collapses full rows and
only then tests for a cell at row 20 or above).

The opponent is given the strongest power the rules allow. After seeing our move it
picks any piece still in the bag (`solution/README.md:29-32`). A **bag boundary**, or
**refill**, is the moment the bag is empty and all seven pieces become available
again.

Call a set of boards `K` **closed** if, from every board in `K` at a refill, the
player can play the next seven pieces against that opponent, never lose on the way,
and have the board after the seventh piece be in `K` again. In the Bend source this
is `closed`, built from `wins` (`Tetris/BoundaryFamily.bend:77-88`):

- `wins(0, s)`: the bag is exhausted and the board is in the family.
- `wins(n+1, s)`: for **every** piece still available there is **some** placement
  that survives and whose result satisfies `wins(n)`.

The theorem `boundary_family_plays_forever` (`Proofs/BoundaryFamily.bend:292-301`)
says: if a family is closed, and the new game wins its first bag into the family,
then one strategy survives every finite legal draw sequence. When the empty board is
itself in the family, entry is free (`solution/README.md:76-79`). The argument is an
induction on bags. For any draw number `n = 7q + r`, `q` complete bags each return
to the family, and the first `r` moves of the next bag were checked as intermediate
moves. A loss would need a first losing draw, and there is no place for it
(`solution/README.md:377-388`).

**Why 5,040 orders are not enumerated.** A bag has 7! = 5,040 orders. Winning each
order separately is not enough, because two orders that start with the same piece
might need different first moves, and the player cannot see which order is in play
(`solution/README.md:34-38`). The right object is a game tree over **states**
`(board, set of pieces left)`. At each state the opponent's choice is an AND over
the pieces left, and ours is an OR over placements. There are only 127 nonempty
subsets of seven pieces, and different orders that reach the same state share one
subtree. A strategy that wins this tree handles all 5,040 orders, with decisions
that agree until the revealed pieces differ.

```text
state = (board after L O I Z J, pieces left {T, S})       AND: opponent picks
                /                              \
        T is revealed                        S is revealed
   OR: we need one good drop            OR: we need one good drop
   T, byte 0x32, clears row 2           S, byte 0x12, clears row 2
                |                              |
        S (only piece left)             T (only piece left)
        S, byte 0x01                    T, byte 0x32
                |                              |
   heights 0 2 3 3 3 1 3 1 1 1         heights 0 1 3 4 3 1 3 1 1 1
   in the family? yes                  in the family? yes
```

(Moves from `solution/README.md:270-297`; byte values from `evidence.json` in the
film folder, a secondary source that agrees with the rotation and column names in
the research README.)

**Why a set and not a single board.** A bag adds 28 cells and each clear removes 10,
so the cell count mod 10 cycles 0, 8, 6, 4, 2, 0. The board cannot return to empty,
or even to the same cell count, in fewer than five bags (35 placements, 14 clears).
This is proved in `Proofs/BoundaryReturnPeriod.bend:90-128` and summarised in
`solution/README.md:46-60`. A family with many boards covers all five stages.

## 2. The candidate set: 111,004,537 boards

The search needs a finite **universe** `U` of boards allowed at a refill. The choice
that worked: **every column solid (no empty cell under a filled one) and at most six
high** (`solution/README.md:164-168`). Such a board is just ten heights from 0 to 6.

```text
row 3   . . # # # . # . . .
row 2   . # # # # . # . . .
row 1   . # # # # # # # # #
column  0 1 2 3 4 5 6 7 8 9
height  0 2 3 3 3 1 3 1 1 1      18 cells; column 0 is empty
index   = the base-7 number 0233313111 = 14,407,086  (derived)
```

Two filters apply. At least one height is zero, because otherwise the bottom row
would be full and would already have cleared. The cell count is even, because each
piece adds 4 and each clear removes 10, so only even boards can follow the empty
board (`STATUS.md:2285-2293`). The count is `(7^10 + 1)/2 − 6^10/2 = 141,237,625 −
30,233,088 = 111,004,537` (`solution/README.md:170-175`; the run log prints
`universe=111004537 ... indices=282475249`).

The heights restriction applies **only at refills**. Inside a bag the search keeps
the exact cells of all 20 rows and allows holes (`STATUS.md:44-46`). There were two
reasons for this split.

- **Exact cells inside the bag are necessary.** Two reachable boards with the same
  skyline and the same summary features can differ in whether they survive the next
  two pieces (`solution/README.md:143-149`). The saved opening also needs a temporary
  hole: 2,887 of the 5,040 first-bag orders create one, and 100 reach height seven
  (`solution/README.md:303-308`).
- **Heights at the boundary make memory trivial.** The index of a board is its ten
  heights read as a base-7 number, column 0 most significant
  (`symbolic.c:3945-3959`). Membership is one bit at that index, with no hash table.
  The whole search state is 4 bits per index over 7^10 = 282,475,249 indices: listed,
  live, and two status bits (`symbolic.c:3917-3926`, `3854-3858`). That is about
  141 MB **(derived)**. The mirror image of a board is the index with its digits
  reversed (`symbolic.c:3985`).

Why six? Lower limits were tried first and failed (section 5).

## 3. Deciding one board for one bag

The core function is `pdecide_h(b, S)` (`symbolic.c:4823-4995`). It answers exactly:
can the player win from board `b` with piece set `S` left, into the current live set?

**State.** A board is ten 32-bit column words, bit `r` of word `c` being row `r` of
column `c` (`symbolic.c:180`). `S` is a 7-bit mask with O = 1, I = 2, S = 4, Z = 8,
T = 16, L = 32, J = 64 (`symbolic.c:194`, `solution/README.md:268`). 127 is the full
bag.

**Placements.** For each piece the code loops over its distinct orientations (1 for
O, 2 for I, S, Z, 4 for T, L, J; `symbolic.c:208`) and columns 0 to 9
(`symbolic.c:4757-4758`). That is at most 162 legal placements over the seven pieces
(`STATUS.md:101-102`). A hard drop needs only the column heights under the piece
(`symbolic.c:4466-4476`).

**Row clears.** If a placement completes no row, the child board is computed
incrementally by replacing up to four columns. If it completes a row, the code calls
the full engine function `play`, which removes full rows, shifts the rest down, and
rejects the move if anything remains at row 20 or above (`symbolic.c:4406-4413`,
`4503-4506`, `221-249`).

**The last piece.** With one piece left there is no recursion. Each placement is
tried and the result is looked up directly: is it solid, at most six high, and is its
live bit set? The first hit wins (`symbolic.c:4826-4856`). These states are not
memoised.

**Two or more pieces.** The state loses as soon as one piece has no winning
placement, and wins when every piece has one. The order of work is chosen to find a
refutation quickly (`symbolic.c:3795-3800`, `4908-4991`):

1. Pieces are taken in order of how often each has refuted earlier states with the
   same pieces left (`pkill`, `symbolic.c:4691-4699`).
2. A piece with no surviving candidate loses at once. A piece with at most four
   candidates is decided immediately.
3. The rest are sorted so that the piece whose best candidate looks worst goes first
   (`symbolic.c:4972-4982`).
4. Within a piece, candidates are tried lowest score first, where
   `score = 32·cells + 64·holes + 2·bumpiness + max height` (`ptscore`,
   `symbolic.c:4708-4714`). The score only orders the tries. It decides nothing.

**Memo.** Results for `(board, S)` with two or more pieces left go into a per-thread
hash table of 64-byte entries: the board, `S`, win or lose, and one chosen move per
piece (`symbolic.c:4613-4617`). The table is capped at 8 MiB per thread and is simply
wiped when full, which loses work but never truth (`symbolic.c:4669-4672`,
`5322-5336`). It is cleared every pass because the target set changes
(`symbolic.c:5358-5359`).

**Move hints.** Placements in separate columns commute, so the orders "p then q" and
"q then p" can reach the same state. A state passes its children the moves it has
already chosen for other pieces, and a hinted move is tried first. This makes
different orders meet in the memo (`symbolic.c:4723-4727`). Measured gain: 25%
(`STATUS.md:2919`).

**Cuts (sound rejections before searching).** A state can be discarded when simple
counting shows no landing in the live set is possible (`symbolic.c:3806-3818`,
`pbound_core` at `4255-4298`).

- *Cells.* For some number `L` of future clears, `cells + 4·|S| − 10·L` must equal a
  cell count that some live board has.
- *Height.* Let `hmax` be the largest height of a live board, here 6. Every nonempty
  row at or above `hmax + L` must be cleared.
- *Holes.* A hard drop cannot reach a covered hole. To end on a solid board, every
  row holding a cell above a hole must be cleared. This is the rule that handles
  temporary holes: they are allowed, but each one creates a debt of rows to clear.
- *Cost.* Clearing a row costs its missing cells. If the forced rows need more cells
  than the `4·|S|` still to come, the state loses.
- *Columns.* The empty cells of forced rows must fit under `|S|` pieces, each at most
  4, 3 or 2 columns wide (`pcolcut`, `symbolic.c:4244-4254`).

The hole rule alone made the search 14 times faster on a test sample
(`STATUS.md:2161-2176`). The cuts were cross-checked by special builds that re-decide
the states a cut rejects and abort if one wins (`STATUS.md:2363-2365`, `2940-2942`).

## 4. The deletion loop

`prune_mode` (`symbolic.c:6166-6503`) computes the **greatest fixed point**: the
largest subset of `U` that is closed.

```text
K = U
repeat:
    next = { B in K : decide(B, full bag) wins into K }
    if next == K: stop
    K = next
```

(`solution/README.md:119-126`; `symbolic.c:3790-3791`.)

**Why deleting one board can kill others.** A board `A` survives a pass only if it
has a strategy whose every branch lands in `K`. If every strategy for `A` has some
branch landing on `B`, the opponent can steer there, so deleting `B` deletes `A` on
the next pass.

**Why deletion is safe.** Suppose a closed family `C` sits inside `K`. Every member
of `C` has a strategy landing in `C`, hence in `K`, so it passes. No member of `C`
can be the first one deleted. Therefore every closed family inside `U` survives to
the end (`solution/README.md:128-135`).

**Why it stops, and why the result is closed.** Each pass that changes anything
removes at least one board from a finite set. When a pass removes nothing, every
remaining board has just been shown to win into exactly the remaining set, which is
the definition of closed.

**Implementation details that mattered.**

- *Mirror symmetry.* Reflection left to right swaps S with Z and L with J. The code
  checks at startup that the universe is mirror-closed and that its engine commutes
  with reflection on random boards, then decides only the smaller board of each
  mirror pair and copies the result (`symbolic.c:3832-3836`, `6202-6223`). Pass 1
  therefore decided 55,506,784 boards, not 111 million (`sky6e.log`).
- *Threads.* Workers take blocks of 256 indices from a shared counter. Each has its
  own memo (`symbolic.c:5302-5317`).
- *Time slices and resume.* A wall limit stops the run with `PRUNE_CUT`, saving the
  live set and the decisions so far. A cut proves nothing
  (`symbolic.c:3845-3848`).
- *Immediate removal (passes 2 to 14).* With `PRUNE_CHAOTIC=1`, a losing board's live
  bit is cleared at once, so later decisions in the same pass use the smaller set. A
  loss is still sound because every set used contains the answer. A win might use a
  board removed later, which only keeps a board one extra pass. A pass that removes
  nothing ran on one constant set, so the stopping point is the same greatest fixed
  point (`symbolic.c:3869-3875`, `5258-5263`).
- *Strategy reuse (last 18 passes).* The 4,636,434 survivors were reloaded as a list
  with the end boards of each found strategy kept. A board is searched again only
  if one of its end boards was deleted (`symbolic.c:3829-3831`, `6389-6397`). The
  greatest fixed point of a sub-list that contains it is the same set
  (`STATUS.md:2718-2724`).

**Recorded counts** (`STATUS.md:2713-2722`, identical to the `live=` values in the
logs):

| Pass | Mode | Boards left |
| ---: | --- | --- |
| start | | 111,004,537 |
| 1 | plain, every board searched | 17,202,197 |
| 2 to 7 | immediate removal | 9,133,987 · 6,749,881 · 5,762,357 · 5,284,611 · 5,025,299 · 4,874,473 |
| 8 to 14 | immediate removal | 4,783,875 · 4,727,350 · 4,692,291 · 4,670,089 · 4,655,864 · 4,646,618 · 4,636,434 |
| 15 to 32 | strategy reuse | removes 1,798 · 1,242 · 1,200 · 870 · 680 · 520 · 406 · 376 · 274 · 204 · 70 · 46 · 54 · 26 · 10 · 10 · 2 · 0 |
| end | | **4,628,646**, empty board included |

The log's last line is `PRUNE_FIXED_POINT live=4628646 root=in H=20 K=127`. In the
final pass only 46 boards needed a fresh search (`sky6e-r14.log`). Because of
immediate removal, a pass number is not a number of bags
(`solution/README.md:222-223`).

A separate confirmation used the older binary, with none of the later speed-ups,
for one plain pass over the family: `removed=0` (`STATUS.md:2739-2743`,
`sky6e-confirm.log`).

## 5. What was tried first, and what each failure taught

| Attempt | Numbers | Lesson |
| --- | --- | --- |
| **Grow forward from empty** (native Bend, beam of four ranked placements, 2026-12-10) | Height ≤ 6, holes ≤ 2: 9,854 starts solved, 1,543,768 pending. Pruning the solved ones alone: 9,854 → 2 → 0 (`STATUS.md:974-978`) | The frontier grows faster than it is solved. Pruning an unfinished collection says nothing. The prune must start from a complete universe (`STATUS.md:984-987`). |
| **Exact safe set of the row-capped game as decision diagrams** | Cap 4 rows, all 1.095 × 10^12 boards: 2,923,245 win one bag, 1,343 win two, none wins three (`STATUS.md:1832`). Caps 5 to 8 hit the memory limit (`STATUS.md:1861-1865`) | No strategy stays within four rows. Sets of all boards do not fit as diagrams above cap 4. |
| **Smaller game as calibration** | Five kinds O, I, S, L, J at cap 4: safe set of 582,129 boards after 29 iterations (`STATUS.md:1935`). A closed family of 796 boards extracted and confirmed by an independent Bend prune (`STATUS.md:2003-2011`) | The whole pipeline works end to end. All seven six-kind games are empty at cap 4 (`STATUS.md:1937-1938`). |
| **Diagrams with only the boundary capped** | 2 rows at refills, 6 inside the bag: cut at its memory share in subset size four (`STATUS.md:1945-1953`) | Switch to deciding listed boards one at a time. |
| **Explicit prune, boards within two rows, any holes** | 1,046,529 → 16,359 → 68 → 0 (`STATUS.md:2092-2105`) | Exact for the real 20-row game. Too low. |
| **Holes allowed at refills** | Height ≤ 4, at most one hole, 2,278,629 boards: empty after six passes (`STATUS.md:2452-2462`) | Boards with a hole cannot sustain themselves. Holes are repaired within a bag. The need is for rougher, taller solid boards (`STATUS.md:2519-2520`). |
| **Six kinds without O, solid, height ≤ 3** | 494,763 → 221,514, closed, empty board in (`STATUS.md:2537-2547`). Adding O empties it in four passes (`STATUS.md:2556-2557`) | Solid boundaries can close. Keep all seven pieces and raise the height. |
| **Solid, height ≤ 3** | 989,527 → 201,929 → 52,274 → 2,687 → 0 (`STATUS.md:2206-2211`) | Dies in 4 passes. |
| **Solid, height ≤ 4** | 8,717,049 boards of both parities; the even half is empty after 9 passes in total (`STATUS.md:2614-2632`) | Dies more slowly. |
| **Solid, even, height ≤ 5** | 25,350,275 → 5,028,062 → ... → 455 → 0 after 28 passes (`STATUS.md:2657-2682`) | Each universe lasted about three times longer than the one below. |
| **Solid, even, height ≤ 6** | 111,004,537 → 4,628,646 | Closed. |

A sample explains the trend: of 800 random solid boards of height ≤ 3, the number
that can end a bag on a solid board of height ≤ B was 165, 435, 608, 661, 676 for
B = 3 to 7 (`STATUS.md:2638-2647`). Headroom helps a great deal up to six and then
flattens.

Speed work made height six affordable: the hole cut (14×), incremental placements and
piece ordering (2.3×, `STATUS.md:2221-2239`), the 4-bit layout (8× less memory,
`STATUS.md:2580-2592`), and fourteen further changes (3.7×, `STATUS.md:2892-2927`).

## 6. The certificate

A list of boards says where to land, not how. The certificate adds the moves
(`solution/README.md:318-326`).

**Generation.** The family file was frozen (SHA-256 `c2b7e056...3aad`). One board per
mirror pair was kept, giving `(4,628,646 + 664)/2 = 2,314,655` starts, where 664
boards are their own mirror image. They were split into 47 chunks of 50,000
(`scripts/family-certificate.sh:31-59`). For each chunk the same C search was run
once more against the frozen family with `PRUNE_STREAM`, which writes out the
strategy it finds (`scripts/emit-family-streams.sh:32-36`, `symbolic.c:5160-5200`).
Each chunk was replayed by the Rust checker before it was published
(`scripts/emit-family-streams.sh:39-42`).

**Record layout** (`scripts/family-bundle/README.md:78-91`,
`symbolic.c:5201-5212`), little-endian:

```text
byte 0     1 .. 40                   41 .. 48        49 ..
+-----+---------------------------+--------------+-------------------+
| 'R' | 10 x u32 column masks     | u64 n        | n move bytes      |
+-----+---------------------------+--------------+-------------------+
file ends with:  'Z'  u64 number of records

move byte:   r r r r c c c c      high nibble = orientation rank
0x32     =   0 0 1 1 0 0 1 0      low nibble  = leftmost column
             rank 3, column 2
```

The **rank** is the position of the orientation's 4 × 4 footprint (bit `4y + x`,
bottom row first) among the piece's distinct footprints in increasing numeric order
(`search-c/verify_family.c:23-26`). For T, rank 3 is the orientation Bend calls R90
(`Tetris/FamilyStream.bend:67`). Of the 7 × 256 = 1,792 piece and byte pairs, exactly
162 are legal moves (`STATUS.md:101-102`).

**No piece labels are stored.** The decoder walks depth first. At each state it
visits the available pieces in the fixed order I, J, L, O, S, T, Z, reads one byte
for each, and finishes that move's whole subtree before reading the next sibling's
byte. So the position in the stream tells the decoder which piece a byte is for
(`scripts/family-bundle/README.md:85-91`). In play, the actual draw selects the
branch.

**Shared continuations.** Within one record, if two histories reach exactly the same
board with the same pieces left, the subtree is stored once and the second visit
consumes no bytes (`Examples/ReplayFamily.rs:238-240`). Without sharing, one record
could need 7 + 42 + 210 + 840 + 2,520 + 5,040 + 5,040 = 13,699 moves
(`Examples/ReplayFamily.rs:43`). The empty board's record needs 2,031 states and
4,015 moves for all 5,040 orders, ending on 502 distinct boards
(`solution/README.md:335-336`).

**Mirror.** A record serves its start and the reflected start. Reflect the board,
swap J with L and S with Z, and reflect each move (`Examples/ReplayFamily.rs:45-69`).

**Totals** (`STATUS.md:57-68`):

| Quantity | Value |
| --- | ---: |
| Records | 2,314,655 |
| States, counted per record | 2,863,882,979 |
| Stored moves | 6,119,978,143 |
| Files | 47 |
| Stream bytes | 6,233,396,661 |
| Board and order pairs covered (4,628,646 × 5,040) | 23,328,375,840 |

The byte total equals moves + 49 header bytes per record + 9 trailer bytes per file
**(derived; it matches exactly)**. The portable ZIP is 3,493,664,421 bytes
(`STATUS.md:319-321`). A record averages about 2,644 moves **(derived)**.

The records remember the start of the current bag. A memoryless rule also exists in
principle (take the first placement from which the bag can still be finished), but
it searches the rest of the bag on every turn and was not what the replays measured
(`STATUS.md:49-55`).

## 7. The checking chain

Two things must hold, and both are needed (`solution/README.md:342-357`).

- **Every record wins.** For each state and each available piece, the stored move is
  legal, survives after clears, consumes the right piece, and the seventh move lands
  in the family.
- **Coverage.** Every board in the family has a record for itself or its mirror
  image. Otherwise a legal last move could land where no instructions exist.

**Rust replay** (`Examples/ReplayFamily.rs`). `move_catalog` (lines 74-119) builds the
byte-to-move table from the canonical engine's own placement list by dropping each
placement on an empty board, so it does not trust the producer's rotation labels.
`walk` (lines 233-307) applies each move with the engine's `apply_piece_placement`,
rejects a loss, applies the reflected move to the reflected board and requires the
two results to be mirror images, and checks both end boards against a 7^10-bit family
set (lines 123-132). Every start and its reflection is ticked off exactly once, and
`2·records − self-mirrors` must equal the family size (lines 326-333, 433-437). It
made 12,239,956,286 engine calls, two per stored move (`STATUS.md:207-212`).

**Native Bend replay** (`Tetris/FamilyStream.bend:157-170`). It decodes the same
bytes and plays them with the Bend game's own draw and play functions. Membership
uses a base-7 key that first rejects any column with a hole or above height six, so
a buried hole cannot pass as its skyline (`Tetris/FamilyStream.bend:8-23`). Coverage
is a scan of all 7^10 = 282,475,249 height tuples: whenever the family set contains
one, the board or its mirror must be among the replayed starts
(`Tetris/FamilyCoverage.bend:24-42`).

**Agreement.** Both programs fold every post-clear board, bag mask and line count
into a running digest. All 47 per-file receipts matched (`STATUS.md:198-201`).

**Earlier independent check.** A separate C program with its own pieces, drop and
clear code replayed a strategy for every one of the 4,628,646 boards in 93 chunks:
5,719,406,683 states, 12,225,095,711 moves, no board above 12 rows. Its engine
matched the Rust engine on 1,000,000 random board and piece pairs
(`STATUS.md:3144-3167`).

**Negative controls.** 21 deliberately damaged inputs were rejected in the archive
check (`STATUS.md:219-222`), and 35 in the later streaming-checker run
(`STATUS.md:103-105`).

| Claim | Status | Where |
| --- | --- | --- |
| A closed family plus entry gives infinite play | Proved in kernel | `Proofs/BoundaryFamily.bend:294` |
| Equal cell counts recur only every 35 placements | Proved in kernel | `Proofs/BoundaryReturnPeriod.bend:92` |
| If the pure replay-and-coverage test returns true at 7 draws and 10 columns, then infinite play from empty | Proved in kernel | `mirrored_streams_play_forever`, `Proofs/FamilyCertificate.bend:148-158` |
| If the checker on family lines and file frames returns true, then infinite play from empty | Proved in kernel | `certificate_sound`, `Proofs/FamilyVerifier.bend:266-274` |
| The empty board's record wins its bag (2,031 states, 502 landings) | Proved in kernel | `STATUS.md:229-234` |
| One later record (stream 007: 517 states, 1,241 moves, 79 landings) joined to it | Proved in kernel | `STATUS.md:277-284` |
| All 2,314,655 records win | Run natively (Rust, Bend) | `OBLIGATIONS.md:245` |
| Every family board is covered | Run natively (Bend scan) | `OBLIGATIONS.md:246` |
| The checker returns true on the real witness, as a kernel fact | **Open** | `OBLIGATIONS.md:244`, `STATUS.md:138-140` |
| Bend game equals Rust engine in general | **Open** | `solution/README.md:460-462` |

The native verdict also relies on file I/O, the driver, the compiler and the runtime
(`STATUS.md:293-294`). The kernel-proved implication treats the witness as opaque
input and contains no proof that the archived files are accepted
(`STATUS.md:95-99`).

## 8. Cost

**Discovery search** (2026-12-14, ten threads, 3.5-hour slices; all from the logs):

| Phase | Wall time |
| --- | ---: |
| Pass 1 (55,506,784 mirror representatives) | 12,602 s, then 161 s after a resume |
| Passes 2 to 6 | 4,388 · 2,641 · 2,030 · 1,768 · 1,628 s |
| Passes 7 to 14 | about 1,550 to 1,840 s each as logged (passes 7 and 14 were also split by a time cut) |
| Passes 15 to 32 | 2,714 s in total (45 minutes, `STATUS.md:2722`) |
| Whole search | about 42,500 s, or 11.8 hours **(derived by adding the six process run times)** |
| Confirmation pass with the old binary | 10,485 s (2.9 hours) |

The first slice of pass 1 searched 148,570,640,251 states and tried
4,565,485,391,130 placements (`sky6e.err`, first statistics block).

**Memory.** The 4-bit layout is about 141 MB **(derived)**, plus an 8 MiB memo per
thread. The project's estimate before the run was "about 400 MB"
(`STATUS.md:2609-2610`). The last 18 passes kept 555,183,744 end-board entries at
4 bytes each, about 2.2 GB **(derived from `sky6e-r14.log` and `symbolic.c:3843`)**.
Peak resident memory of the discovery run itself: **not found** in the logs.

**Machine.** The logs say `threads=10`. The computer holding the logs is an Apple
M1 Pro with 10 cores and 32 GB **(inference: I read this from the host, and
`STATUS.md` names an M1 Pro only for other experiments)**.

**Certificate and checks** (`STATUS.md:357-377`, `126-131`; runs overlapped, so wall
times must not be added):

| Step | CPU s | Wall s | Peak memory |
| --- | ---: | ---: | ---: |
| C generation of 47 streams (summed) | 14,320 | 7,885 | 197 MB |
| Full Rust replay with reflections | 553 | 965 | 74 MB |
| Bend replay and global coverage | 2,596 | 14,976 | 565 MB |
| Bend scan of all 7^10 keys alone | 101 | 106 | 591 MB |
| Kernel: implications and move catalog | 580 | 721 | 1.26 GB |
| Kernel: streaming-checker implications (later run) | 738 | 933 | 1.68 GB |

## 9. Pseudocode, following `symbolic.c`

```text
# ---- decide one state: pdecide_h, symbolic.c:4823 ----
decide(b, S, hints):
    if S is empty:
        return LIVE[index(b)]

    if S has one piece p:                       # last piece, never memoised
        for each orientation, each column 0..9:
            nb = hard-drop p on b               # fast path; engine `play` if a row fills
            skip if illegal or any cell at row >= 20 after clears
            skip if nb's height or cell count occurs in no live board
            if nb is solid, heights <= 6, and LIVE[index(nb)]:
                return WIN
        return LOSE

    if hints is none and not cut_passes(b, S):  # children were cut-tested when generated
        return LOSE
    if memo has (b, S): return memo[(b, S)]

    hinted = [];  need = []
    for p in S, most-refuting piece first:      # per-thread counts, per value of S
        S2 = S without p
        if hints[p] exists and its child passes the cut:
            hinted.add(p);  continue
        cand[p] = children of every placement of p that pass the cut,
                  minus children the memo already knows lose
        if the memo already knows one child wins: record that move;  continue
        if cand[p] is empty:               memo[(b,S)] = LOSE;  return LOSE
        if |cand[p]| <= 4:
            if not try_all(p, cand[p]):    memo[(b,S)] = LOSE;  return LOSE
            continue
        need.add(p)

    for p in hinted:                            # the hinted move alone first
        if decide(hinted child, S2, hints) == WIN: record it;  continue
        generate p's other candidates
        if none, or not try_all(p, them):  memo[(b,S)] = LOSE;  return LOSE

    sort need by each piece's best candidate score, worst first
    for p in need:
        if not try_all(p, cand[p]):        memo[(b,S)] = LOSE;  return LOSE

    memo[(b, S)] = WIN, with one move per piece
    return WIN

try_all(p, candidates):                         # ptry, symbolic.c:4802
    order by score = 32*cells + 64*holes + 2*bumpiness + height, lowest first
    put the hinted move, if any, at the front
    for c in order:
        if decide(c, S2, hints) == WIN:
            record the move;  copy c's chosen moves into hints
            return true
    return false

cut_passes(b, S):                               # pbound_core, symbolic.c:4255
    for L = max(0, nonempty_rows(b) - hmax) upward while 10*L <= cells(b) + 4*|S|:
        if cells(b) + 4*|S| - 10*L is not the cell count of any live board: continue
        forced = nonempty rows at height >= hmax + L
                 plus rows holding a cell above a hole      # targets are solid
        if forced rows (plus rows needed to get down to hmax) exceed L: continue
        cost = missing cells of forced rows
               + cheapest way to pay for the other L - |forced| clears
        if cost <= 4*|S|: return true
    return false
    # also: the empty cells of forced rows must fit under |S| pieces (pcolcut)

# ---- one pass and the outer loop: prune_mode, symbolic.c:6380 ----
LISTED = bit set over 7^10 indices: some height 0, even cell count
LIVE   = LISTED
verify the universe and the engine commute with left-right reflection
pass = 1                                        # or resume from prune.state
loop:
    live0 = count(LIVE)
    STATUS[i] = PENDING for every live i
    if strategies are kept:                     # last 18 passes only
        for each live i with a stored end-board list:
            if every end board is still live: STATUS[i] = WINS
            else: forget the list
    hmax, set of live cell counts = scan(LIVE)
    clear every thread's memo

    in parallel, threads take blocks of 256 indices:
        for each i with STATUS[i] == PENDING and i <= mirror(i):
            if decide(board(i), all seven, none) == LOSE:
                STATUS[i] = LOSES
                if immediate removal: clear LIVE[i] and LIVE[mirror(i)] now
            else:
                if strategies are kept: walk the found strategy, store its end boards
                STATUS[i] = WINS
    if the time limit was hit: save state, print PRUNE_CUT, exit   # proves nothing

    copy each result to the mirror image
    LIVE = { i : STATUS[i] == WINS }
    removed = live0 - count(LIVE)
    save prune.state
    if removed == 0: break
    pass += 1

write family.txt
print PRUNE_FIXED_POINT live=count(LIVE) root=(in if the empty board is live else out)
```

## 10. Unconfirmed items and source disagreements

- **Immediate removal applies to passes 2 to 14 only.** `solution/README.md:222`
  says "From pass two, removals could take effect immediately". The logs show
  `PRUNE_CHAOTIC on` for passes 2 to 14 and not for the last 18, which ran on a
  listed universe with kept strategies. The source refuses that option outside the
  4-bit layout (`symbolic.c:6352-6355`), and `STATUS.md:2718-2720` says the last
  phase used `PRUNE_SKY=0`. The README sentence is imprecise, not wrong about the
  result.
- **Machine and peak memory of the discovery run** are not recorded in the files I
  read. The machine above is an inference.
- **The 12-row maximum** is from the 93-chunk C verification, whose strategy differs
  slightly from the 47-file certificate. A maximum height for the certificate's own
  moves: not found.
- **Negative controls: 21 or 35.** Both figures are in `STATUS.md`, for two different
  runs (lines 219-222 and 103-105).
- **Order of adversary and orders.** The statement that beating the adaptive opponent
  is the same as one online strategy beating all 5,040 fixed orders is my wording of
  `solution/README.md:29-38`. The source states the two halves separately.
- **Film folder pin.** The film's `README.md` cites research commit `7363932a`. The
  checkout is now at `3c99fe82`, with `solution/README.md` edited since. Every figure
  I compared (the 33 pass counts in `evidence.json`, the worked example, byte `0x32`)
  still matches.
