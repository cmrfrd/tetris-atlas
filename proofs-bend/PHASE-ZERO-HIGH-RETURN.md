# Phase-zero returns at 150 and 160 cells

The target is the fixed family of 321 normalized phase-eight boards.
A qualifying phase-zero start must guarantee a five-bag handoff into
that family under every legal draw, using only the current piece and
bag remainder. The lower tiers have exactly 56 qualifying starts.
[PHASE-ZERO-RETURN-TIERS.md](PHASE-ZERO-RETURN-TIERS.md)

| Occupied cells at start | Exact first-I preimage of the suffix upper set | Excluded by next-draw screen | Resolved by forward search | Qualifying starts |
| --- | ---: | ---: | ---: | ---: |
| 150 | 5,457 | 5,410 | 47 losses | 0 |
| 160 | 244 | 244 | 0 | 0 |

The reverse pass reuses the checked lower occupancy layers and
independently verifies 322 partitions across the 63 suffix masks
at each tier. The exact first-I preimage includes every possible
winning start. The screen excludes candidates with an impossible
next draw. Forward search resolves the remaining candidates under
universal draws and existential placements using the Bend Game
kernel. The final audits check complete candidate coverage and
report zero unresolved starts.

## Consequence for renewal

From a phase-four board with at most 94 occupied cells, one bag
leaves at most 122 cells and a second bag leaves at most 150.
Every phase-zero successor able to guarantee a five-bag handoff
into the 321 would therefore have to belong to the 56-board
union. The checked first-I ingress rules out a guaranteed handoff
into that union from any phase-two board through 122 cells.
Consequently, a closed policy whose phase-eight slice lies in
the current family requires phase-four boards with at least
104 occupied cells. All 2,776 cataloged phase-four boards are
excluded, with arbitrary legal placements allowed.

An independent check compares the 107 cataloged phase-four boards
at 94 cells against the 5,457 first-I candidates at 150 cells.
Any two-bag route between those areas preserves all initial cells
because it adds exactly 56 cells and clears zero lines. No
candidate contains a cataloged source column by column.

## Evidence and resource use

The reverse passes take 110.35 and 37.23 seconds respectively
at 157.7 and 143.2 MiB peak RSS per observed command. The
150-cell forward search takes 0.47 seconds at 202.3 MiB.
At most four Game workers run concurrently. Aggregate RSS was
unmeasured. The local evidence index is
`artifacts/phase-zero-five-bag-150/delivery.json` at revision
`9b860d75`, SHA-256
`5b48d1cb7dcf0ce065afa196cab547592ca3422f2f62a9da2d00bd934de089d9`.

`make -C proofs-bend check` passed all four entries. The full
Bend and Rust suites and optional kernel verdict were skipped.
The higher phase-zero tiers, unrestricted closure and guaranteed
safe entry from empty remain open.
