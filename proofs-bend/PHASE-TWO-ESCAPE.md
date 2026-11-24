# Complete a sixth-bag handoff outside the phase-two avoidance slice

Start from the [348 phase-two boards](PHASE-FOUR-ESCAPE.md) reached
by the folded fourth-bag policy. Screen 280 checked fifth-bag options
from the fresh cohort and the reusable option audit. Consider sources
outside the [95-board avoidance target](PHASE-ZERO-ESCAPE.md).
Select two starts with small unchecked phase-zero frontiers and two
with high incoming multiplicity per unchecked board.

## Reduce the fifth-bag frontier and verify its continuation

Keep the first five placements of each selected fifth-bag policy.
Try five terminal height bounds from three through eight. Twelve of
the twenty attempts pass compiled Bend, pressure checking and
paired replay. The other eight encounter a remaining-draw obligation
without an offer at the requested height.

The successful fold with the smallest continuation gap starts at
`00000003030307030100` and uses height six. Its destination set
shrinks from 432 to 288, and its unchecked phase-zero starts from
409 to 252. Before adding continuations, supported bag orders increase
from 329 to 702, with increases on all seven first draws.

All 252 fresh sixth-bag policies pass compiled Bend, strict pressure
checking and independent replay of all 5,040 orders per start. The
previous catalog supplies policies for the other 36 starts. The
four-worker batch took 63.1 seconds at 81.1 MiB peak RSS per
observed command.

The exact Atlas check binds all 288 endpoints to the admitted
sixth-bag starts. It rejects an omitted destination and an
incorrect terminal bag. A separate replay of the fourth bag
reproduces the exact endpoint histogram and confirms that 15 of
the 5,040 orders reach this start. Composing with the 781,315
three-bag prefixes gives **11,719,725 four-bag prefixes**. Every
fifth- and sixth-bag order after those prefixes has a checked
policy, covering 297,699,766,560,000 six-bag sequences on this route.

The expanded catalog has 16,875 options at 15,799 starts. The
sharded checker streams 25,146,699 destination edges in 28.6
seconds at 24.7 MiB peak RSS. It verifies successive survivor
counts of 60, seven and zero. The selected phase-two board is
the sole new first-round survivor and drops in the second round.

## Check the 26-board phase-two target

Include the selected start and its reflection in the prior
24-board phase-two slice. At full phase-four capacity, with a
202-cell budget, two inverse enumerators check 79 exact layers.
Six masks hit caps and 42 have missing dependencies. A conservative
upper pass verifies 113 masks including the full bag. The two
full-bag upper starts are byte-identical to the earlier ones, and
their checked policies still apply. The passes take 137.5 and 94.4
seconds at 220.3 and 208.9 MiB peak RSS per observed command.

Both winners remain inside the previously avoided phase-four
slice. The [five-phase argument](FIVE-PHASE-AVOIDANCE.md) extends
to **97 boards** and includes all 60 first-round survivors. A
closed safe set and guaranteed entry from empty remain open.

## Locate exact obligations for a further pruning round

Stream the checked catalog and count each option's exact destinations
outside the first-round survivors. Six phase-two starts each have an
option whose only outside destinations are

- `00030103010101010100`
- `03000103010101010100`

Both phase-zero boards already have checked one-bag policies. If both
survive the first pruning round in an extended catalog, the six
specified phase-two starts survive the second round. The audit binds
each conditional promotion to its exact checked option.

Every phase-eight first-round survivor belongs to the previously
audited 18-board phase-eight slice. The empty I-first upper layer for
that slice rules out making either phase-zero board return to those
current survivors, even with arbitrary legal placements. The proposed
promotion therefore depends on adding viable phase-eight destinations
outside the current slice. Those policies remain open.

## Reduce both phase-zero continuation gaps

Test these two starts with the first five placements fixed.
Neither has an offer for every last-two-draw obligation at terminal
heights three, four or five. Both pass at heights six and eight.
The height-six folds preserve all 5,040 orders per root under
compiled Bend, pressure checking and paired Game replay.

| Phase-zero start | Original endpoints | Folded endpoints | Original unchecked | Folded unchecked |
|---|---:|---:|---:|---:|
| `00030103010101010100` | 1,130 | 602 | 1,099 | 529 |
| `03000103010101010100` | 1,604 | 846 | 1,527 | 718 |

The two missing sets share three boards. Verifying next-bag policies
from all 1,244 distinct missing boards would supply the continuation
coverage needed for the proposed first-round promotions.
[The follow-up](PHASE-ZERO-PROMOTION.md) verifies all 1,244
programs and checks the resulting six second-round survivors.

At source revision `c7ddf807`, the SHA-256 digests are

- Composition and catalog `artifacts/phase-two-escape/delivery.json` `dda2323a02b9c354d694eaece0e42ca9a2c994c6c22be266d64a38b9713c1944`.
- Ingress `artifacts/phase-two-escape-ingress/delivery.json` `a6360350a7b3866a63bfcd5f99dba9e116bc6e350515eed983aca6c0c2b4831a`.
- Conditional promotion `artifacts/phase-two-escape/promotion.json` `a1ff5b91a5d8dba3bca5313fb308d08354562b82f69f8440e4967d05ad81f1cf`.
- Phase-zero folds `artifacts/phase-zero-promotion/folds-reduced/summary.json` `a0f329ad0535e06995cfaeea473222b04f771c4e7f0af52591e37c89d48e0df2`.

Focused compiled Bend, replay, inverse enumeration and closure checks
passed. `make check` passed all four ordinary entries covering 132
Bend files. The full Bend test suite, optional kernel verdict and
root Rust gates were skipped for this documentation-only change.
