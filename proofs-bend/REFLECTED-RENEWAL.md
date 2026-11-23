# Reflected phase-six targets

[RENEWAL-SUFFIX.md](RENEWAL-SUFFIX.md) supplies the candidate K with 1,922
exhausted boards and checked one-bag continuations into the broader pressure
family. A seven-piece return from phase eight always ends in phase six,
since seven placements add 28 cells and each cleared row removes ten.
This experiment enlarges the phase-six destination and holds the other
phases fixed.

## Checked continuations for 104 more boards

Of the 119 phase-six starting boards in K, 104 have an exact reflection
absent from K. Reflect each board by reversing its ten columns, swap S
with Z and L with J in the bag and draw slots, and transform placements
through the previously checked finite shape catalogue. For a shape of
width `w`, a move at column `x` reflects to column `10 - w - x` with the
mapped rotation. The transform is checked twice on every source row,
including move sentinels and references.

All 104 resulting programs pass fresh compiled Bend graph acceptance,
strict row-by-row Game replay into the broad pressure family, and
independent enumeration of all 5,040 next-bag orders per root. The
524,160 replays finish at exhausted phase-four boards. Their results
supply finite continuations from each new start. The enlarged target
K′ contains 2,026 exact starts with phase 0, 2, 4, 6 and 8 counts of
27, 35, 31, 223 and 1,710.

The fixed portfolio still has empty closure. Each of the 1,922 old
programs had at least 174 distinct exits from K, and each of the 40
prior repairs had at least 228. Adding 104 states leaves at least 70
and 124 outside destinations respectively. The fresh reflected
programs each have at least 262 outside destinations in the widened
target. The checked exhausted-empty alternative still returns to the
930 phase-eight boards. Removing roots without a complete in-set
option reduces the portfolio from 2,026 roots to the empty-board
root and then to zero. This result covers the supplied choices.

## Use the original index for reflected hints

The one- and two-piece bank from
[PHASE-EIGHT-RANK-TWO.md](PHASE-EIGHT-RANK-TWO.md) still holds 990,579
exact states over 1,133 source tables. A miss may query the reflection
of the same complete eleven-word state in the original index. The
four-MiB lookup filter is followed by exact 44-byte SQL comparison.
The projection uses the same physical table and transforms its row
only as needed. This avoids storing and indexing another copy of the
bank. Compiled Game and exact Bend acceptance verify a projected
two-draw program for each of the 21 pair masks. Their controls reject
a removed leaf and a wrong terminal bag.

Across the 1,710 frozen phase-eight programs, the untrusted profile
finds 7,621 extra supported rank-two occurrences in the 1,626,322
requests. The highest total rises from 638 to 758 out of 5,040 orders.
This profile counts suffix support with the first five decisions fixed.

The same ten actual first-bag endpoints receive 70 new searches,
one per possible next piece. These finish under the four-million-call
per-query cap in 112.32 observed seconds with 187,980,389 transitions
and no complete response. A second pass on three of the ten starts
allows each of the two remaining draws to use a different original
or reflected singleton source. Its 21 queries reach the cap in
62.90 observed seconds with 84,000,000 transitions and no complete
response or newly assembled rank-two row. The results leave those
first-piece responses UNKNOWN for unrestricted play.

## Which held decisions still need to change

Replay the original 11,970 counter prefixes from their exact roots
using compiled Bend Game and the widened target. At rank two, try
all successful sixth moves for the adversarial draw and all final
moves for each surviving reply. The previous prefix still gives a
counterstrategy in 11,865 cases. In the other 105, both remaining
draws can now reach K′. These cases share 71 distinct full states.
All 71 receive three-row certificates with both orders checked
in compiled Game, exact K′ membership, and fresh compiled exact Bend
acceptance. Each certificate uses at least one of the new phase-six
destinations, and all 71 states hit the virtual reflected pair index.
The removed-leaf and wrong-bag controls reject for each.

For all 105 rescued cases, a different prefix consistent with the
same frozen program yields a fresh counterstrategy into K′. The
checker verifies the new prefixes and enumerates all replies at
their decisive tails independently of the hint index. Together the
two runs cover each first draw of every frozen phase-eight program.
Changing only the final two actions still cannot give all-order
one-bag return into K′ for those 1,710 programs. The adversarial
prefixes identify where an earlier decision needs revision. A
different online policy or longer horizon remains open.

[FIFTH-MOVE-RENEWAL.md](FIFTH-MOVE-RENEWAL.md) changes the fifth move
where a complete three-draw continuation is possible and verifies exact
obstructions under the frozen first four decisions.

## Evidence and bounds

The new data are under `artifacts/reflected-renewal/`. The target
descriptor SHA-256 is
`1ba3680862c72e337003e929f15304a503521800c5679f70c2448c9490211c2e`.
The delivery audit binds the exact target difference, old index,
programs, acceptance and control receipts, both search cohorts and
both counter runs. The new finite controls use the compiled
Game and exact DAG checker from the existing Bend sources. The
shape catalogue and host projection remain finite checked tooling.

At most four Game processes run concurrently across discovery and
acceptance. The searches cap memo entries at 32,768, generated plus
imported rows at 65,536, tables at eight MiB, open source handles at
eight and discovery plus export replay at sixteen million calls.
SQLite uses eight-MiB page caches per connection, disables mmap and
uses file-backed temporary storage. The largest search or counter
command RSS observed from `time -l` is 137,117,696 bytes. These are
per-command observations and structural limits.

The maintained Game, proof sources and build gates are identical
to the preceding fully checked revision. This experiment ran fresh
finite replay and acceptance rather than rerunning the full Bend
suite. BendTT, native/SQLite gates and root Rust gates were skipped.
Certified safe closure and guaranteed entry from empty remain open.
