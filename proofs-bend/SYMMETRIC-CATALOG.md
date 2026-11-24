# Test renewal with both board orientations

[The surviving policy catalog](PHASE-FOUR-PRUNING.md) needs new
phase-two and phase-four boards to contain a reachable closed family.
Add the horizontal reflection of every catalog option and screen the
projected menu. Check the resulting phase targets independently with
arbitrary legal placements.

## Screen the reflected options with a single catalog pass

Reverse the ten column bytes of each exhausted board. Use the smaller
of the two exact keys to represent its pair during pruning. Add the
original and reflected choices at each such pair. A reflected policy
must still be checked on the original Game, with its piece identities,
action codes and column positions reflected as well.

Stream the checked 12,739-option catalog and its 18,491,774 endpoint
edges. Drop options that already leave the expanded menu. Then prune
the remaining options on their full endpoint sets. A separate pass
unfolds both orientations of the initially eligible options and
repeats pruning with physical board keys. It reproduces the same
option lists and survivors.

| Pruning round | Reflection classes | Physical boards |
|---:|---:|---:|
| Before pruning | 11,003 | 21,990 |
| One | 35 | 69 |
| Two | 7 | 14 |
| Three | 0 | 0 |

The projection has an empty fixed point even with every reflected
option provisionally available. The pass took 5.75 seconds at 24.2 MiB
peak RSS. It is a host graph calculation over the checked endpoint
receipts. Positive policies in the subsequent Game checks require
individual replay.

The 69-board set includes the original 15 phase-two survivors and
three reflected additions. Its 20 phase-four boards consist of the
original 18 and two reflected additions. These two exact target
slices are the inputs to the compiled Bend checks.

## Check the 18 phase-two destinations

At full phase-four capacity (budget 202), the exact pass checks 79
nonempty masks. Six hit caps and 42 are omitted for missing dependencies.
A conservative propagation checks the full bag using known draw constraints
and independently enumerates 116 exact or upper layers in total.

The full-mask upper layer contains exactly `00000300030307010303` and
its reflection, `03030107030300030000`. Both have a 162-row policy.
Compiled Bend certificate checking and separate Game replay verify all
5,040 orders from each board. The reflected policy reaches the two new
phase-two boards `01010303010101010003` and `01010303010101010300`.
Both policies fail the removed-leaf and wrong-terminal-bag controls.
Thus the two raw board keys are the exact full-capacity winning layer
for the new 18-board target. Each already belongs to the phase-four
slice of the previous catalog.

The exact and upper passes took 95.5 and 74.4 seconds, with at most
four Game workers and 200.7 MiB peak RSS per observed command.
The first independent enumeration rejected the larger seed under a
15-row limit copied from the prior run. The corrected enumeration binds
all 18 seed boards in both passes. At source revision `539ac0c9`,
the delivery receipt in `artifacts/symmetric-phase-two-handoff/` has
SHA-256 `4f08d7ff155b21b402e025a7bfc81b765af12880f4e2b7ff9143695975c9bdb9`.

## Check phase-six entry to the 20 phase-four destinations

At full phase-six capacity (budget 204), restrict the inverse
calculation to the 63 nonempty masks available after I. The exact
pass checks 55 layers, with one capped mask and seven omitted
dependencies. Conservative propagation and independent inverse
enumeration establish 61 known layers, including an empty six-piece
upper layer. I first therefore rules out guaranteed entry into
the 20 phase-four boards from any reachable phase-six boundary.

This rules out safe closure within the 69-board set and all its
subsets, even with arbitrary legal moves. A reachable bag-closed
family must contain a phase-four board outside the 20. It must
also contain a phase-two board outside the 18, since otherwise
all its phase-four starts would be confined to the two winners
and the same I-first obstruction would block renewal.

The passes took 67.1 and 13.4 seconds with four workers and peaked
at 211.8 MiB per observed command. Measured command peaks give
no aggregate memory bound. The delivery receipt at revision
`539ac0c9` is under `artifacts/symmetric-phase-four-ingress/`,
SHA-256 `14a328ff62d2030ecd22da2774d0c3d0c983f8f12a09ad641822ce13d8b6aebf`.
Focused graph, inverse and replay checks passed. Full Bend,
optional and Rust suites were skipped for these documentation
changes. A larger closed family and guaranteed entry remain open.
