# Fifth-bag returns to checked phase-zero boards

The selected programs verify a fifth-bag continuation for
355,453,153,088 covered four-bag orders from empty. After tail
repairs, **10,452,778,765,848** of the corresponding five-bag
orders end on a checked phase-zero continuation board.
**2,500,013,243,586** of those orders end at the exhausted empty
board. Certified safe closure remains open.

## Compose the fourth-bag frontier

Use the 284 selected fourth-bag programs and their exact counts
from [WEIGHTED-FOURTH.md](WEIGHTED-FOURTH.md). A separate Game
replay checks all 5,040 next-bag orders for each program and
matches its complete endpoint histogram. Weight the histograms
by the incoming counts to obtain 235,681 phase-two boards
and 458,961 program-to-board edges. These account for all
4,638,455,881,920 covered four-bag orders.

Search for an empty-board return from the eight highest-weight
two-cell boards. All eight reach the producer work cap and remain
UNKNOWN. Separately, search the 128 highest-weight reflection
groups with an exhausted height-four pressure target. The 124
successful direct programs and 122 reflected counterparts pass
compiled Bend, strict pressure replay and independent checks of
all 5,040 orders. Four direct searches remain UNKNOWN. The
246 accepted programs cover 1,791,483,891,563,520 five-bag orders
under the selected earlier programs.

## Repair the last two moves

The original candidate has 27 phase-zero continuation starts.
Reflect the 26 nonempty boards and their programs. Fresh
compiled Bend and independent all-order replay verify each
reflection. The resulting 53 exact phase-zero boards form the
target for the tail repairs.

Extract 6,289 singleton offers from the accepted rank-one
renewal bank, including 68 into the exhausted empty board.
Use exact column and bag words for original and reflected
hints. At rank two, replace a suffix when both possible draws
have a legal first move to a checked singleton empty reply.
Otherwise retain the earlier choice and try a final move into
the phase-zero target. Prefer empty over another covered
destination.

The first repair pass stopped on a row-to-state width mismatch.
The corrected pass supplies the eleven state words to Game and
keeps the row metadata separate. It uses 250 two-piece
replacements and 414 final-move changes in 184 programs.
Fresh compiled Bend and independent pressure replay accept every
changed program. Paired replay of all orders preserves the
first five decisions, every previously covered order and
every existing return to empty. It checks exact membership at
both terminal boards.

| Destination | Before repair | After repair |
|---|---:|---:|
| Any of the 53 checked phase-zero boards | 7,512,002,909,639 | 10,452,778,765,848 |
| Exhausted empty board | 1,914,202,254,132 | 2,500,013,243,586 |

No selected fifth-bag program reaches the phase-zero target for
every order of its next bag.

## Exact closure check on the recorded choices

Add the new starts to the existing renewal candidate. The
result contains 2,804 exact exhausted boards, with phase
0, 2, 4, 6 and 8 counts of 53, 278, 284, 479 and 1,710.
Verify 3,763 selected program options against their exact
endpoint receipts. For each root, allow any checked option
whose complete endpoint set lies within the remaining family.

Only the checked exhausted-empty program has all its endpoints
in the enlarged candidate. Its endpoints are 930 phase-eight
boards. The fixed-point computation therefore reduces the
candidate from 2,804 roots to one and then to zero. This
exclusion applies to the recorded choices. Other strategies
and longer returns remain open.

## Evidence and limits

The artifacts and independent coverage audit are under
`artifacts/five-phase-return/`. Checking all 284 fourth-bag
histograms takes 4.93 observed seconds. The fifth-bag cohort
takes 66.18 seconds and the corrected paired tail pass takes
73.93 seconds. At most four Game processes run concurrently.
SQLite uses eight-MiB page caches, mmap disabled and file-backed
temporary storage. The largest observed command RSS was
94,126,080 bytes. Weighted composition keeps endpoint counts
on disk.

Fresh finite checks pass. The maintained Game and proof sources
are unchanged, so the full Bend suite, optional BendTT and
native/SQLite gates, and root Rust gates were skipped.


[EXACT-EMPTY-RETURN.md](EXACT-EMPTY-RETURN.md) exhausts the empty
target across full-height states and explains the limitation of
using exhausted empty as the sole renewal destination.
