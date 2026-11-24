# Check ingress to the widened phase-two target

The [one-clear sixth-bag handoff](ONE-CLEAR-SIXTH.md) adds one
first-round catalog survivor outside the earlier 87-board avoidance
target. Add that phase-two board, `07030103000003010100`, and its
reflection, `00010103000003010307`, to the existing 22-board phase-two
slice. This tests whether more phase-four boards can guarantee an online
handoff to the enlarged slice.

## Check the full-bag winning starts

A phase-four board has at most 174 occupied cells by normalized
capacity and its residue modulo ten. The inverse pass uses a budget of
202 cells including the seven remaining pieces, with the actual
20-row liveness bound. For each remaining-bag mask, a winning parent
has some successful move into the corresponding child layer for every
available piece. Enumerate predecessors in packed columns and
independently reconstruct them in row grids. Both use compiled Bend
Game to check the actual transitions.

The two enumerators agree on 79 exact layers. Six masks hit a cap and
42 masks lack a completed dependency. A separate upper-bound pass
drops draw constraints whose child bounds are missing and verifies bounds
for 113 masks, including the full-bag mask. Its two full-bag starts
match the earlier 22-target upper layer byte for byte. The two existing
5,040-order policy witnesses still apply because their exact leaves
belong to the original slice. Their compiled Bend checks and their
removed-leaf and wrong-bag controls are bound by digest.

The exact and upper passes used up to four Game workers. They took
134.6 and 90.8 seconds and peaked at 234.0 and 206.9 MiB RSS per
observed command, respectively. The first run was rejected by a
stale 22-row assertion in the independent verifier. The corrected run
binds both enumerations to the 24 exact seed boards.

## Extend the five-phase avoidance argument

Both full-bag phase-four winners lie inside the already avoided
22-board phase-four slice. At each phase-four boundary reached by
the [five-phase adversary](FIVE-PHASE-AVOIDANCE.md), it can therefore
force loss or a surviving board outside the new 24-board slice.
The phase-two winners for ingress into phase zero are also inside
the new slice, so the earlier fifth step still applies. The
adversary can avoid the resulting **89 boards** at every positive
bag boundary from empty, using the same other four phase slices.
The audit verifies that the 89 include all 58 survivors of the
first catalog pruning round.

## Extend the audited opening on O-first

The independently checked first-draw preimages grow after O, I,
S, Z and T. An exact join with the audited third-bag frontier finds
two reached starts newly admitted by those bounds, both after O.
For each start, the old upper bound excludes a return to the
22-board target on O-first. A bounded solver finds a single
terminal board for each new 720-order suffix. Compiled Bend and
separate Game replay accept both, and removed-leaf and wrong-bag
controls reject both.

Graft each response into a complete fourth-bag policy and check every
order in compiled Bend and paired Game replay. All placements on the
other six first-draw branches match their respective baselines.
The two starts are reached by 639,190 distinct three-bag prefixes
under the audited opening, giving 3,221,517,600 checked four-bag
orders. The two O-first branches have these exact destinations.

| Three-bag prefixes | O-first four-bag prefixes | Exhausted destination |
|---:|---:|---|
| 346,391 | 249,401,520 | `07030103000003010100` |
| 292,799 | 210,815,280 | `00010103000003010307` |

The first branch composes with the checked fifth- and sixth-bag
handoff. It covers **6,334,197,650,432,000 six-bag sequences** from
empty under the audited opening and the indicated fourth-bag draw.
Replaying the continuation from the reflected destination remains
open. Counts from separate openings are reported separately.

## Check closure with the two new fourth-bag policies

The catalog now has 16,367 options at 15,293 starts. The sharded rank
checker reads 24,357,448 endpoints in 27.4 seconds at 24.9 MiB peak RSS.
The first two pruning rounds still leave the same 58 and seven starts.
The third round removes the remaining seven. A surviving policy-closed
family and guaranteed entry from empty remain open.

## Locate phase-four options outside the audited slice

Stream the 16,365 options before the O-first grafts and join exact starts against
the weighted third-bag frontier. The 751 reached options outside
the audited phase-four slice include a program at
`00000001030000000100` reached by 781,315 three-bag prefixes. Its
460 destinations include 400 without a checked whole-bag policy,
the smallest such gap in the scan. All 460 lie outside the widened
phase-two target. This is a candidate for deeper endpoint folding
or a different target.

The [follow-up](PHASE-FOUR-ESCAPE.md) folds this candidate and verifies
a fifth bag from all 348 terminal boards.

At source revision `c1e0a7ff`, the receipts under `artifacts/one-clear-sixth-phase-two/` have SHA-256 digests

- Full-height ingress and avoidance `e7b6e1c27f44b9c5f07c63065da77beb3f505cfa527a7aa6f9545bcb2077b861`.
- Streamed option selection `ec46b4c0229a21a0e47114be2065c40ce0bc9967d08ea3c3338c4a0050a60932`.
- O-first composition and closure `483adcc813300218516cce2bd99596ae2e7a6cfb189c0b4f524405734f872b6f`.

Focused compiled Bend acceptance, replay, negative controls and sharded
rank checking passed. The first `make check` stopped at
`Examples/T24Return.bend` while the rank checker was running. The
isolated `make check` passed all four entries and covered 132 Bend
files. The full Bend suite, optional kernel verdict and root Rust
gates were skipped for this documentation-only change.
