# Complete phase-zero return classification

The target is the fixed family of 321 normalized phase-eight boards.
A qualifying phase-zero start must guarantee that the next bag ends
in that family under every legal draw, using only the current piece
and bag remainder. Each target has four more checked bags, giving
five checked bags from each qualifying start. The lower tiers have
exactly 56 qualifying starts.
[PHASE-ZERO-RETURN-TIERS.md](PHASE-ZERO-RETURN-TIERS.md)

| Occupied cells at start | Exact first-I preimage of the suffix upper set | Excluded by next-draw screen | Resolved by forward search | Qualifying starts |
| --- | ---: | ---: | ---: | ---: |
| 150 | 5,457 | 5,410 | 47 losses | 0 |
| 160 | 244 | 244 | 0 | 0 |
| 170 | 0 | 0 | 0 | 0 |
| 180 | 0 | 0 | 0 | 0 |

The reverse pass reuses the checked lower occupancy layers and
independently verifies 322 partitions across the 63 suffix masks
at each tier. The exact first-I preimage includes every possible
winning start. The screen excludes candidates with an impossible
next draw. Forward search resolves the remaining candidates under
universal draws and existential placements using the Bend Game
kernel. The final audits check complete candidate coverage and
report zero unresolved starts. Normalized boards have at most 180
occupied cells and phase-zero counts are multiples of ten, so the 56
known starts are the complete phase-zero predecessor set.
[NORMALIZED-CAPACITY.md](NORMALIZED-CAPACITY.md)

## Consequence for renewal

From a phase-four board with at most 94 occupied cells, one bag
leaves at most 122 cells and a second bag leaves at most 150.
Every phase-zero successor able to guarantee a one-bag handoff
into the 321 would therefore have to belong to the 56-board
union. The checked first-I ingress rules out a guaranteed handoff
into that union from any phase-two board through 122 cells.
Consequently, none of the 2,776 cataloged phase-four boards
can guarantee a three-bag return to the 321, even with arbitrary
legal placements.

An independent check compares the 107 cataloged phase-four boards
at 94 cells against the 5,457 first-I candidates at 150 cells.
Any two-bag route between those areas preserves all initial cells
because it adds exactly 56 cells and clears zero lines. No
candidate contains a cataloged source column by column.

## Exclude the handoff at full height

A normalized phase-two board has at most 172 cells. Adding four
cells per remaining piece gives an initial budget of 200, which
cannot increase after a legal placement. With this full budget the
column and row-grid enumerators agree on all 31 nonempty suffix
masks after I then L, for the union of all 56 phase-zero boards.
The five-piece layer contains two boards that can guarantee the
remaining handoff. Exact fixed-draw preimages give 27 boards
before L and 455 before I. Any phase-two start with a full-bag
policy into the union must occur among these 455.

Exhaustive forward checks through compiled Bend Game eliminate
284 of those starts by drawing L then I. Each of the remaining
171 has an obstructing three-draw prefix containing I, L and one
other piece. For each prefix, every sequence of legal placements
either fails during the prefix or misses the exact winning layer
for the remaining pieces. A separate replay checks every assigned
obstruction, shard coverage and each candidate's ability to
answer I then L. There are no unresolved phase-two starts.

At a phase-two bag boundary the adversary can therefore force a
loss or a phase-zero endpoint outside the 56. From there another
bag can force a loss or a phase-eight endpoint outside the 321.
The choice of the next draw uses only the current history and
the current bag's remaining pieces. For a fixed online policy
this constructs legal bag permutations that defeat guaranteed
entry. From empty, which lies outside the 56, start by avoiding
the 321 on the first bag. The cell-count phases then cycle
through six, four and two before the next zero and eight.
Repeating the obstruction avoids the 321 at every bag boundary,
or the game ends before entry. This also excludes any nonempty
bag-boundary closed set whose phase-eight slice is contained in
the current 321, since such a set must contain a phase-two state
that can force the needed handoff.

## Evidence and resource use

The four reverse passes take 110.35, 37.23, 19.92 and 15.25
seconds respectively at 157.7, 143.2, 138.5 and 116.3 MiB
peak RSS per observed command. The 150-cell forward search
takes 0.47 seconds at 202.3 MiB.
At most four Game workers run concurrently. Aggregate RSS was
unmeasured. The local evidence index is
`artifacts/phase-zero-five-bag-150/delivery.json` at revision
`9b860d75`, SHA-256
`5b48d1cb7dcf0ce065afa196cab547592ca3422f2f62a9da2d00bd934de089d9`.

`make -C proofs-bend check` passed all four entries. The full
Bend and Rust suites and optional kernel verdict were skipped.
The 170- and 180-cell results are indexed by
`artifacts/phase-zero-five-bag-180/delivery.json` at revision
`a993fc78`, SHA-256
`65e459c5facf21fbce65d0e05b3f60bfc4c0070f3518edd88f188c87bc139383`.
The full-height mixed-target reverse pass took 49.61 seconds at
105.8 MiB peak RSS per observed command. The two forward
screens and the independent replay checked 286,040, 3,985,680 and
3,837,461 transitions respectively. The local evidence index is
`artifacts/phase-two-56-full-height/delivery.json` at revision
`a993fc78`, SHA-256
`c28c50b3d3063dec5d6969cf210e20cd93cce28bacde9765cc33b1506fdf0ea4`.
The result is exhaustive finite verification with Bend Game and
the recurrence argument above. Closure and guaranteed safe
entry from empty through other target families remain open.
