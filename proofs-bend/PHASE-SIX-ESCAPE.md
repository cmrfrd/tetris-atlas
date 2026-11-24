# Fold two reached phase-six policies for a ninth-bag handoff

The [eighth-bag handoff](PHASE-EIGHT-ESCAPE.md) reaches a set of 572
phase-six boards after bag seven. Screen two checked eighth-bag
options with small continuation gaps and two with high incoming
weight per unchecked destination.

## Preserve the first five placements

Try terminal heights three, four, five, six and eight. All four
policies pass the height-eight fold, compiled Bend, pressure
checking and paired Game replay of all 5,040 orders. With each
of the smaller heights, at least one last-two-draw obligation
has no offer. The folds preserve the first five actions.

Choose the fold with the smallest continuation gap and the other
fold with the largest incoming weight per unchecked board. Their
height-eight phase-four frontiers are disjoint.

| Phase-six start | Original destinations | Folded destinations | Original unchecked | Folded unchecked |
|---|---:|---:|---:|---:|
| `070307070301071f3003` | 360 | 234 | 360 | 234 |
| `030f0707070307070403` | 1,535 | 766 | 1,524 | 754 |

## Check the ninth-bag continuation starts

Freeze the 988 missing destinations. The first search batch uses
the strict height-eight and pressure target, a power-16 cache,
sixteen million work units and an eight MiB output cap. Each
search has a fifty-second external wall limit. Retries check the
canonical exhausted height-eight target using the same caps.
Each accepted retry still requires compiled Bend acceptance and
an independent replay of every order. Its endpoints receive the
canonical height and bag guarantee.

The first canonical retry wrapper reused a replay check that still
required the strict pressure predicate. The corrected wrapper
checks the exact canonical boundary and reruns Game replay against
the retained search tables. Neither wrapper changes hard-drop,
line-clear or bag semantics.

The corrected canonical pass verifies 31 of the 256 initially
unresolved starts. Refold both predecessor policies while excluding
the 225 remaining keys. These alternate folds keep the first five
actions fixed, satisfy the canonical height-eight boundary and pass
compiled Bend and paired replay. Their endpoint sets contain 235
new continuation obligations. The additional search uses a
thirty-two-million-work cap and the same cache and output limits.

A separate repair search holds the first four moves fixed and varies
the last three. It tests the exact checked destination set, then a
wider height-eight target that also admits boards outside the unresolved-key
set with at most 44 cells or height at most six. Both attempts for each
start stop at an obligation without an offer in the specified target.

Independent checks bind each blocked request to a reached state in
the original fold. For all 34 successful actions on its current draw,
they exhibit a next draw for which every pair of remaining placements
misses the tested target. Each blocked request admits an all-order
reply to the unrestricted canonical height-eight boundary. The two
wider-target failures have 24 and 30 successful first-action choices
under that unrestricted test. The exclusions apply to the tested
targets with the first four placements fixed.

The repaired search admits 65 of the 235 additional starts. Altogether
the three search passes verify 828 new continuations. They take
353.8, 119.2 and 206.3 seconds, with 83.8 MiB maximum observed
RSS per command. Across the two
phase-six starts, the repaired policies have more verified ninth-bag
continuation orders than their original folds.

| Phase-six start | Eighth-bag orders with a verified ninth bag, original | Eighth-bag orders with a verified ninth bag, repaired | Repaired destinations still open |
|---|---:|---:|---:|
| `070307070301071f3003` | 3,921 | 4,540 | 49 |
| `030f0707070307070403` | 4,576 | 4,700 | 121 |

## Check weighted coverage and closure

Preserve both original folds as alternatives. Compile and replay
the repaired eighth-bag graphs and bind their exact destination
histograms to the new catalog. The positive Atlas gate for every
eighth-bag destination remains open at both starts because of
170 unresolved continuations. Every admitted destination has a
verified ninth-bag policy for all 5,040 orders.

Replaying the two preceding seventh-bag graphs reproduces their
exact endpoint histograms. After weighting those histograms by
the prior route from empty, **5,515,430,727,590,784,000 eighth-bag
prefixes** reach a checked ninth-bag start. This is 93.2 percent
of the eighth-bag prefixes across these two branches. Each covered
prefix supports all ninth-bag orders.

The independent disk-backed rank checker processes 29,203,405
edges across 19,499 options at 18,414 starts. The 30.4-second run
peaks at 26.1 MiB RSS. The three pruning rounds retain the same
64, thirteen and zero starts as the previous catalog. No change
to safe closure or guaranteed entry follows from these increments.

## Check the 12-board phase-six slice

Add the two selected phase-six starts and their reflections to
the earlier eight-board slice. At full phase-eight capacity,
with a 206-cell budget, fix I as the first draw. The packed-column
producer and independent row-grid verifier agree on all 63
nonempty suffix layers. The six-piece layer after I is empty.
The exact run took 68.3 seconds with up to four workers and
140.2 MiB peak RSS per observed command. The upper audit reuses
the complete exact layers and launches no additional Game jobs.

The [five-phase avoidance argument](FIVE-PHASE-AVOIDANCE.md)
extends to **105 boards**, since I-first blocks entry into the
widened phase-six slice from every phase-eight start. The other
four slices carry forward. All first-round catalog survivors
still belong to the earlier target.

At source revision `c0b2f38a`, the SHA-256 digests are

- Composition and closure `artifacts/phase-six-escape/delivery.json` `05a7c1c71d33968842ca10a0e8fbc2c11ceafc0f3ce621b9d30033dfb39841f1`.
- Ingress `artifacts/phase-six-escape-ingress/delivery.json` `a69d234d2f02362dd6929825199f8fb48dcc261af699e11dc99adcc9ee762fd5`.
- Local counterchecks `artifacts/phase-six-escape/repair-three/delivery.json` `10211f157c660a07d12cf07d78587250ac622d92c933a6700e08ad9efb6a2664`.

Focused compiled Bend, independent replay, fixed-prefix counterchecks,
inverse enumeration and closure verification passed. `make check`
passed all four ordinary entries covering 132 Bend files. The full
test suites, optional kernel verdict and root Rust gates were skipped
for this documentation-only change.

[WIDE-BOUNDARY.md](WIDE-BOUNDARY.md) resolves the 170 outstanding
ninth-bag starts using taller canonical destinations.
