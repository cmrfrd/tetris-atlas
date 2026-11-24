# Complete a fifth-bag handoff outside the avoided phase-four slice

The [phase-four option scan](ONE-CLEAR-SIXTH-INGRESS.md#locate-phase-four-options-outside-the-audited-slice)
selects `00000001030000000100` from 751 checked options at reached
phase-four starts outside the 89-board target. This four-cell board
appears after 781,315 three-bag prefixes under the audited opening.
Its starting policy needs continuations at 400 of 460 destinations.

## Fold the last two moves

Freeze all placements up to the first five moves of the fourth bag.
Try height limits four, five, six and eight for the exhausted
destinations. Enumerate actual Game replies over the last two draws.
Prefer destinations with checked continuations, then share exact
endpoints across requests. Each response depends on the current
draw and the remaining bag state.

Height four gives a request with no two-move offer. Heights five, six
and eight pass compiled Bend checking, strict pressure checking and
paired Game replay of all 5,040 orders. The chosen height-five fold
reduces distinct destinations from 460 to 348 and unresolved
continuations from 400 to 254. It raises the number of orders already
reaching a checked continuation from 1,069 to 1,791, with increases
for each of the seven possible fourth-bag first draws.

## Admit the new options

All 254 fresh height-eight fifth-bag policies pass compiled Bend,
strict pressure checking and independent full-order replay. The batch
takes 67.5 seconds at 81.5 MiB peak RSS per observed command. It
uses up to four workers, sixteen million work units per job, power-16
cache, and an eight MiB producer output cap. Each job also has a
fifty-second external wall cap.

The exact Atlas check accepts all 348 starts and rejects deletion
of a destination and a wrong terminal bag. Paired replay covers
all 5,040 fourth-bag orders. A fresh exact query in the third-bag
frontier bound by digest confirms the 781,315 incoming prefixes. Composition covers
all 3,937,827,600 corresponding four-bag orders and all
**19,846,651,104,000 five-bag sequences** on this route. This count
uses the selected opening and is reported separately from other
opening policies.

The expanded catalog has 16,622 options at 15,547 starts. The
sharded rank checker streams 24,748,408 destination edges in 27.5
seconds at 25.0 MiB peak RSS. It leaves 59, seven and zero after the
successive rounds. The folded phase-four start is the only new survivor of
the first round and lies outside the old phase-four target. It
drops in the next round. A policy-closed family remains open.


## Check the wider phase-four target

Add the new start and its reflection to the 22 phase-four boards.
A phase-six start has at most 176 occupied cells, so the full-capacity
budget for the bag is 204. Fix I as the first draw and compare packed
column and independent row-grid inverse enumeration on the six
remaining pieces. The exact pass checks 55 layers. One mask hits a cap
and seven masks lack a completed dependency. The independent upper pass
can weaken draw obligations with missing layers. It checks 61 layers
and produces an empty upper layer for the six-piece mask after I.

This extends the [five-phase avoidance argument](FIVE-PHASE-AVOIDANCE.md)
to **91 boards**. I-first from phase six can avoid the widened phase-four
slice or force loss. The next step still applies because the two
winners for ingress into the phase-two slice belong to the old phase-four
slice. The other phase slices and their obstructions carry forward.
All 59 first-round catalog survivors lie inside the widened target.
There is no nonempty bag-closed family within those candidates, since
every closed family must visit phase six and then phase four.

The exact and upper passes took 87.0 and 16.3 seconds with up to four
Game workers, at 222.7 and 147.4 MiB peak RSS per observed command.
The full proof goal still needs a larger safe family and guaranteed
entry from empty.

At source revision `19a47115`, the SHA-256 digests are

- `artifacts/phase-four-escape/delivery.json` `7eaaf639ba70b80e5806131a2ca089caa81df1bca0aef8ae2687d01e2a8a99e7`.
- `artifacts/phase-four-escape-ingress/delivery.json` `ffa12c5d557fe9a4b6273abc6aeab253da695f71fdecbbc341e2c1fcb160a301`.


Focused compiled Bend, replay, inverse enumeration and closure
checks passed. `make check` passed all four ordinary entries and
covered 132 Bend files. The full Bend suite, optional kernel
verdict and root Rust gates were skipped for this documentation-only
change.

[PHASE-ZERO-ESCAPE.md](PHASE-ZERO-ESCAPE.md) checks the
new phase-zero target against all 348 endpoints and tallies
the checked sixth-bag continuations through the 254 fresh starts.
