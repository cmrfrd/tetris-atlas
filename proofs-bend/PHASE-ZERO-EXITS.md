# Check two phase-zero exits through bag seven

The [compact sixth-bag route](SIXTH-BAG-HANDOFF.md) reaches
1,342 newly checked phase-zero boards. Their sixth-bag
programs finish at phase eight. Compare their exact
endpoint receipts against the 2,046 phase-eight starts in
the closure menu. Every new program exits that menu on at
least one order. The smallest gap is 511 distinct boards.

## Fold the sixth bag and check its destinations

Try terminal heights four, six and eight at the three
starts with the fewest unchecked destinations. Keep the
first five placements and fold the last two. Height four
leaves at least one draw without an offer at each start.
Five alternatives pass compiled Bend, pressure checking
and paired replay of all 5,040 orders.

Select the fold with the smallest remaining gap. Among
the other two starts, select the one with the most
incoming play under the compact fourth- and fifth-bag
policies. Both use height eight. The original programs
remain available as options.

| Phase-zero start | Original destinations | Folded destinations | New programs required | Local fourth- and fifth-bag orders |
|---|---:|---:|---:|---:|
| `010f070f0f0f030b0e06` | 511 | 282 | 282 | 5,040 |
| `000f0103070703030103` | 598 | 329 | 310 | 35,280 |

The two sets of newly required starts are disjoint.

## Resolve the higher-weight handoff

The initial eight-worker run accepts 531 starts and reaches
the search budget on 61. A repeat at a higher work limit
accepts one of the seven unresolved starts for the higher-weight
route. Folding again against the expanded catalog yields
another 18 checked starts. A canonical height-eight boundary
search accepts 11 programs without the stricter pressure
target. All 11 pass the compiled checker and independent
all-order replay under that boundary.

Use the height-six alternative for the higher-weight route.
It has 331 exact destinations, including 73 that remained
unchecked before this pass. The strict pressure search
accepts 70 of the 73. Canonical and reflected searches resolve
the last three. The first reflected pass
fails when recording an omitted phase field. The existing
replay and pressure receipts verify the two completed
reflections. Raising the reflected work limit supplies the
remaining checked reply. An initial canonical replay also
used the strict pressure assertion. Checking the canonical
height and exhausted-bag condition corrects that mismatch.

Across the combined search, 633 distinct new starts have a
checked seventh-bag policy. Ninety-four queried starts
remain unresolved. Compiled Bend accepts the 331-board
handoff and rejects removal of a reached leaf or a wrong
terminal bag. The other selected start still has 40
unchecked destinations in its best tested fold.

## Compose the exact weights and recheck closure

Independent replay of the fourth-bag policy checks its
two destinations with 2,520 orders each. The paired
fifth-bag receipts give the exact weights for the two
phase-zero starts. Multiply those weights by the 54,782
audited three-bag prefixes and the supported sixth- and
seventh-bag continuation counts.

| Phase-zero start | Reached five-bag prefixes | Checked sixth-bag orders per prefix | Checked seven-bag orders |
|---|---:|---:|---:|
| `010f070f0f0f030b0e06` | 276,101,280 | 4,815 of 5,040 | 6,700,315,422,528,000 |
| `000f0103070703030103` | 1,932,708,960 | 5,040 of 5,040 | 49,093,899,918,336,000 |

The two disjoint routes cover **55,794,215,340,864,000
seven-bag orders** under the audited opening. The
10,440-option menu has 9,452 starts. The complete new
handoff adds one phase-zero survivor to the first pruning
round, for 33 total. The second round retains the same
single phase-four start as before, and the third leaves
the menu empty. Safe renewal and guaranteed entry remain
open.

The artifacts are under `artifacts/phase-zero-exits/` at
revision `fed56f13`. The initial eight-worker continuation
batch took 142.0 seconds with peak RSS of 81 MiB per
command. The folds peaked at 318 MiB and the streaming
audit at 47 MiB. The delivery digest is
`dae04aeac7591ea77ee6a65685d997a1564b182ac27f0a17e4533b015e8f213e`.
Focused checks passed. The full Bend, optional and Rust
suites were skipped for this documentation-only change.


[THIRTY-THREE-TARGET.md](THIRTY-THREE-TARGET.md) checks the
33 first-round boards against arbitrary placements and
excludes guaranteed positive-time entry from empty.
