# Smaller verified two-bag entry

The hybrid online policy covers all **25,401,600 ordered pairs of bags** from
actual empty init. It reaches **574,209 exact second-bag boards**, about
35 percent fewer than the original 879,134-board frontier into the same
height-eight and half-deficit-twenty family. The hybrid is a separate
certificate. Its endpoint family still needs a closure proof.

The subsequent [terminal fold](TERMINAL-FRONTIER-FOLD.md) preserves
this entry's first-bag policy and selected continuation starts. Its revised
final moves reduce the separate second-bag frontier to 487,963 boards.

## Select the first response and compose exact continuations

The [original entry](STRICT-TWO-BAG-ENTRY.md) supplies the first-bag programs
for O, S and Z. The [new R entry](RANK-TWO-SEARCH.md) supplies I, T, L and J.
The first move codes in O/I/S/Z/T/L/J order are 8, 1, 7, 7, 24, 3 and 4.
The player selects a response after seeing the first draw. At each later
decision the program uses only its current state and draw.

The assembler projects reachable rows from the seven chosen programs, folds
identical complete rows with the same references, and adds the actual init
root. The resulting exact graph has 3,869 rows. Independent replay checks
all 5,040 orders and reaches 930 exhausted states, compared with 1,638 in the
original entry. Compiled exact Bend accepts the graph into the explicit
Atlas of these 930 continuation starts. Removing a reached start, changing
all target bags from exhausted to 127, or omitting the O response at init
each causes rejection.

Of the 177 endpoints from the four R programs, 144 already had checked
continuations into the original height-eight and half-deficit-twenty family.
The other 33 were frozen as separate jobs. Each used the native producer
from the original entry repairs, with a sixteen-million-work cap, power-16
cache, eight MiB table cap and fifty-second external cap per command. All
33 passed canonical compiled Bend, exact admission into the pressure
family and independent replay of all 5,040 next-bag orders. The first
launch stopped before dispatch on a mistaken binary identity comparison.
The corrected launch binds the binary directly to an accepted original
repair report. Both logs are retained.

The original hybrid composition binds 897 reused and 33 fresh continuations
by their full eleven-word roots, exact tables, acceptance receipts and
independently enumerated endpoints. A separate disk audit matches every
program and the complete set of edges and endpoints. Since each of the
5,040 first-bag orders reaches one of those roots, multiplying by 5,040
counts all ordered pairs without enumerating the full product. This first
version reaches 574,925 distinct boards.

## Local repair and the next frontier

Fifteen new second-bag boards were selected across the five represented
physical cell counts, with three high-incidence starts per cell count.
Fourteen have checked third-bag continuations into the same family.
One 46-cell board remained UNKNOWN at the work limit. In this exact
entry it had only one predecessor at the first-bag boundary.

A checked legacy program starts on the mirror of that predecessor.
The repair reverses its columns, exchanges S with Z and L with J,
and remaps each placement using the checked finite shape catalog.
The transformed graph passes fresh compiled Bend, actual pressure
checks and independent replay of all 5,040 orders. Its 664 endpoints
replace the old program's 1,809 endpoints for the same exact start.
The unresolved board is absent from the transformed endpoint set.

The separate repaired database has the same 930 continuation starts,
971,526 edges and 574,209 distinct second-bag boards. The exact state
difference adds 190 and removes 906 boards. All other parent programs
and edges compare equal. The removed UNKNOWN is detached from this
selected policy. Its earlier query remains UNKNOWN. Thirteen of the
fourteen fresh third-bag positives are still reachable, and the earlier
checked continuation worklist supplies 71 further exact matches. This
accounts for 84 distinct third-bag starts and leaves 574,125 open.

## Exact R boundary interface

Alongside the broader entry, the direct successor census enumerates all
forty move codes for all seven draws at every R state and actual init.
An independent loop replays all 373,520 calls and reconstructs the six
exact rank-six index hits, after folding aliases by complete successor.
At the exhausted empty board and actual init, T has two direct hits each.
Two other R boards each have a single direct hit, one for J and one for T.
A direct miss leaves open a response that needs search or a different
target.

A follow-up runs all seven queries from each of those three exhausted
roots, plus O-first queries from 24 previously untested I/L/J entry
endpoints. Fresh full acceptance gives four responses from the exhausted
empty root and the J and T responses from the other two roots. The
24 new O probes and the other fifteen missing responses finish without
positive certificates. None of these roots has a complete checked next-bag
response into R.

## Bounds and evidence

The work uses at most four Game workers, bounded tables, and file-backed
SQLite with eight MiB page caches and mmap disabled. The disk frontier
retains exact full states and edges. It avoids retaining all ordered
bag-pair traces and does not establish a hard aggregate RSS bound.

Artifacts are under `artifacts/hybrid-entry/` and
`artifacts/rank-six-ingress/`. The repaired frontier has digest
`0b557444286b21262ac7384d2709e9be7cd80b32603bae483e833f20fc3f1083`.
The delivery audit binds all concrete acceptances and the repaired
state and program comparisons. These are compiled Bend and host checks.
The maintained Game, pure proof corpus, acceptance wrapper and builds
match the preceding revision. The previous full Bend gate passed on
those sources. BendTT, native/SQLite and root Rust gates were skipped
for this isolated documentation and computation change.
