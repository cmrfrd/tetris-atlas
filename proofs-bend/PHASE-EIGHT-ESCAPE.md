# Fold two reached phase-eight policies and check their eighth bags

The [seventh-bag handoff](PHASE-ZERO-PROMOTION.md) ends bag six at
1,438 phase-eight boards outside the 97-board avoidance target.
Select four checked seventh-bag options from that frontier. Two
have small continuation gaps and two cover many incoming prefixes
per unchecked destination.

## Preserve the first five placements

Try terminal height bounds three, four, five, six and eight for each
of the four options. Seven of the twenty attempts pass compiled Bend,
strict pressure checking and paired Game replay. The other thirteen
have a last-two-draw obligation without any offer at the tested height.

Choose the height-six fold with the smallest continuation gap and
the other height-six fold with the greatest incoming weight per
unchecked destination. Paired replay covers all 5,040 orders per root
and verifies preservation of the first five actions on every order.

| Phase-eight start | Original destinations | Folded destinations | Original unchecked | Folded unchecked |
|---|---:|---:|---:|---:|
| `00070107030303070101` | 395 | 241 | 385 | 220 |
| `030101010303070f0900` | 680 | 336 | 673 | 323 |

The two missing sets are disjoint. Four workers check the 543
continuations under the same strict height-eight target. The first
pass accepts 538 and hits the sixteen-million-work cap on the other
five. All five are destinations of the second selected fold.

Three capped checks pass when retried at sixty-four million work
units. The cache and output caps stay fixed. Two remain unresolved.
Exclude their exact keys and fold the weighted policy again with
the same first five placements. The repaired fold reaches 331
boards. The two newly needed destinations both pass. The exact
original capped attempts remain available without a losing verdict.

## Check both exact handoffs and the expanded catalog

Compiled Bend accepts the two final seventh-bag policies against their exact
241- and 331-board continuation Atlases. Both reject an omitted
destination and a forged terminal bag. Independent replay of
both preceding sixth-bag policies reproduces the endpoint
histograms. Joining to their incoming weights reaches the two
selected phase-eight boards on 566,918,352,000 and
7,029,787,564,800 six-bag prefixes.

Each of the **7,596,705,916,800 reached six-bag prefixes** supports
every seventh- and eighth-bag order. This covers
192,968,485,016,186,880,000 eight-bag sequences from empty on these
selected branches. Earlier prefixes follow the same checked Z-first
route. The continuation batches and recovery took 113.7, 8.3 and
1.8 seconds, with 83.8 MiB maximum observed RSS per command.

Keep the original weighted fold as an alternative. The final catalog
includes 543 new continuation starts and three fold options. The
rank checker streams 27,985,489 edges across 18,667 options at
17,586 starts in 27.9 seconds at 26.3 MiB peak RSS. The successive
live counts are 64, thirteen and zero. Both selected phase-eight
starts are new first-round survivors. The second-round set stays the same.

## Check the wider phase-eight slice

Add the two selected starts and their reflections to the prior
18-board slice. Check I-first from phase zero at full capacity
with a 208-cell budget. Packed-column and independent row-grid
enumeration agree on 51 exact layers. Two masks hit caps and ten
depend on incomplete layers. An independently verified upper pass
covers 60 masks and finds an empty layer for the six pieces after I.

The [five-phase avoidance argument](FIVE-PHASE-AVOIDANCE.md) extends
to **101 boards** at positive bag boundaries from empty. The new
phase-eight slice has 22 boards. The other slices and their
obstructions carry forward. All 64 first-round survivors belong
to the new target. The exact and upper passes took 65.5 and
24.7 seconds at 190.2 and 187.6 MiB peak RSS per observed command.
Safe closure and guaranteed entry from empty remain open.

## Audit the reached phase-six continuation gaps

The two seventh-bag folds jointly reach 572 phase-six boards.
Among 543 fresh options outside the phase-six avoidance slice,
the smallest unchecked phase-four frontier has 360 destinations.
Its start, `070307070301071f3003`, is reached by
14,059,575,129,600 seven-bag prefixes on the composed route.

At source revision `0b09f52a`, the SHA-256 digests are

- Composition and closure `artifacts/phase-eight-escape/delivery.json` `1d6b7908ecbbee3051226fc9380d2c1e12cb3d4bedacbee1aa062009310e9a5b`.
- Ingress `artifacts/phase-eight-escape-ingress/delivery.json` `15fb288ff515724bd3b9805ed562caa03261008bee2353275da9f73d4cce96c9`.
- Weighted selection `artifacts/phase-eight-escape/phase-six-candidates.json` `70b621cca5127d23582937fdd0c812c211f4a6b622b559271daa687376abad08`.

Focused compiled Bend, replay, negative controls, inverse enumeration
and closure checks passed. `make check` passed all four ordinary
entries covering 132 Bend files. The full test suites, optional kernel
verdict and root Rust gates were skipped for this documentation-only
change.

[PHASE-SIX-ESCAPE.md](PHASE-SIX-ESCAPE.md) checks the two
repaired eighth-bag policies and verifies ninth-bag coverage for
93.2 percent of their weighted eighth-bag prefixes.
