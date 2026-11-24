# Check four reached phase-zero destinations

The [phase-four handoff](PHASE-FOUR-ESCAPE.md) reaches 348 phase-two
boards with checked fifth-bag programs. None belongs to the twelve
starts that force a full-bag handoff into the
[17-board phase-zero target](SEVENTH-PHASE-ZERO-RETURN.md). Widen that
target with boards that have a checked next bag.

## Select phase-zero starts with checked exits

Stream the 16,622-option catalog. Restrict incoming options to the
348 phase-two sources and outgoing options to phase-zero starts with
checked programs. Exclude the 17 previous targets and singletons
under reflection. This yields 866 candidates. Choose one with the
fewest unchecked phase-eight destinations and a second from another
reflection class with the greatest ratio of reached source count to
unchecked destinations. Count distinct sources across the supplied
options. Include the two reflected phase-zero starts.

| Selected start | Distinct phase-two sources with an edge | Unchecked phase-eight destinations |
|---|---:|---:|
| `01030301030101000000` | 36 | 441 |
| `00030303030101000000` | 47 | 468 |

These are catalog edges. The source counts do not require selecting
those particular options in one composed policy. Fresh replays check
the actual chosen continuations separately.

## Check all-order ingress into 21 phase-zero boards

Test the 17 earlier boards and these four new boards at full phase-two
capacity, with a 200-cell budget including the seven pieces. Packed
column and independent row-grid inverse enumeration agree on 79 exact
layers. Six masks hit a cap and 42 remain uncomputed in that pass.
A conservative pass relaxes missing draw obligations and independently
checks 113 upper layers. Its full-bag layer contains exactly the same
twelve starts as before. Their already checked policies end in the
smaller target, which supplies the matching lower bound.

The exact and upper passes used four workers. They took 119.8 and
81.1 seconds at 202.1 and 209.9 MiB peak RSS per observed command.
The first wrapper invocation stopped before inverse work because the
selection script shadowed Python's `select` module. Renaming it
resolved the import.

All twelve winners are inside the previously avoided phase-two slice.
The [five-phase argument](FIVE-PHASE-AVOIDANCE.md) therefore extends to
**95 boards** at positive bag boundaries from empty. The other four
slices stay as in the 91-board audit. The 95 include all 59 first-round
catalog survivors.

## Check the first draw at every reached board

Evaluate all forty canonical actions for each of the seven possible
first draws from each of the 348 reached boards. Compare actual
successful successors against the independently verified six-piece
upper layers for both targets, using complete board words and the
actual consumed bag mask. This takes 97,440 placement calls, with up
to four workers and 57.4 MiB peak RSS per observed command. It avoids
materializing a full-board preimage for each draw.

Neither target admits a successor to the upper layer after O, I, S, Z,
L or J at any of the reached starts. After T, one reached start has a
successor in both upper layers. Upper-layer membership leaves the
sufficiency of that response open. O-first alone thus obstructs
forcing the expanded target from every reached start of this
fourth-bag policy, even allowing arbitrary legal placements in bag five.

## Count checked sixth-bag branches of the selected policy

All four added phase-zero policies pass fresh compiled Bend and
independent replay of all 5,040 orders per start. Their exact
destination sets match the earlier receipts.

For the 254 newly added fifth-bag policies from the phase-four handoff,
propagate order multiplicities through each checked decision DAG and
replay its terminal moves with Game. Compare the exact terminal set
for each policy with the independent all-order replay receipt. The
tally uses 493,834 terminal placements in four shards, peaking at
145.4 MiB RSS per observed command. Join exact terminal keys against
the verified catalog and multiply by the incoming fourth-bag weights.

Within those 254 starts, 412,708,553,245 five-bag prefixes reach
a board with a checked sixth bag. Each such prefix supports every
sixth-bag order, giving **2,080,051,108,354,800 six-bag sequences**
under the selected opening. The four new target boards together
account for 44,784,913,294,800 of these sequences. The tally covers
the 254 fresh policies. Coverage through the other 94 fifth-bag starts
and closure of an onward safe family remain open.

The selection, inverse work, first-draw scan and weighted tally
receipts under `artifacts/phase-zero-escape/` are bound by
`delivery.json` at source revision `420c5a4b`, SHA-256
`cdb5433ef45dc345aa773b31ebd32123727d2aebb7d493d13164b80af9c135a3`.

Focused compiled Bend, independent replay, inverse enumeration and
weighted tally checks passed. `make check` passed all four ordinary
entries covering 132 Bend files. The full Bend suite, optional kernel
verdict and root Rust gates were skipped for this documentation-only
change.

[PHASE-TWO-ESCAPE.md](PHASE-TWO-ESCAPE.md) compresses a fifth-bag
policy and completes a sixth bag from all 288 destinations.
