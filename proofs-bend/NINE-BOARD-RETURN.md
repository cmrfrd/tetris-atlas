# Exact obstruction for the nine-board first-round set

The nine starts that survived the first pruning round in
[PHASE-CLOSURE-GAPS.md](PHASE-CLOSURE-GAPS.md) cannot guarantee
a one-bag return to that exact set. The result exhausts the
placement choices for every current draw under canonical hard
drop. A nonempty subset of these boards cannot be closed at every
bag boundary either.

## Check the exact return game backward

Freeze all nine board keys with exhausted bags. A full bag
adds 28 occupied cells before clears, so the cell count
modulo ten advances by eight. For each source phase, seed the
matching successor phase from the nine boards. Let the budget
be the maximum source cell count plus 28. When `r` pieces
remain and the board has `n` cells, each move decreases
`n + 4*r` by ten per cleared row. The budget therefore
includes every path from that phase's source boards.

Use the exact inverse recurrence from
[EXACT-EMPTY-RETURN.md](EXACT-EMPTY-RETURN.md). At each mask,
take the complete inverse image of one available draw's
winning layer. Replay the candidate placement in compiled Bend
Game, then exhaust the forty move codes for every other
available draw against its winning layer. Preserve all 20
playable rows and up to 24 pre-clear rows. The packed-row laws
justify restricting the carrier to boards with no interior
empty row and no existing full row. The independent checker
reconstructs deleted rows in a row grid and chooses a
different tie break when picking an inverse draw. Its exact
state set matches the producer for every enumerated layer.
If a verified child layer is empty, the parent is empty because
the adversary can choose that draw.

| Source phase | Source boards | Occupied-cell budget | Winning suffix states with six pieces | Winning starts with seven pieces |
|---:|---:|---:|---:|---:|
| 0 | 2 | 38 | 15 | 0 |
| 2 | 1 | 30 | 0 | 0 |
| 4 | 1 | 42 | 0 | 0 |
| 6 | 1 | 34 | 0 | 0 |
| 8 | 4 | 46 | 7 | 0 |

All 635 positive-rank layers complete. The two implementations
independently enumerate 505 layers. Empty-child induction
discharges the other 130. An independent Python audit binds
the seed words and budgets, verifies the exact child descriptors
and layer hashes, checks every empty-child step and confirms
that all rank-seven layers are empty.

## Check individual first draws

The only nonempty six-piece layers are for first draws of S,
Z or T from phase zero or phase eight. For each of the nine
actual starts, independently test every piece and all forty
placements. No successful first placement reaches a state
that can force return to the nine-board target over the
remaining orders. Thus knowing the first draw gives no
guaranteed return from any of these starts.

The exclusion concerns the exact nine-board target and a
one-bag horizon. Larger families and policies that return
after more than one bag remain open.

## Evidence and bounds

The local artifacts are under `artifacts/nine-board-return/`.
The forward SQLite search caps work at sixteen million
charged operations and wall time at 45 seconds per query.
All nine hit the wall cap and remain UNKNOWN from that search.
The exact backward calculation takes 41.3 seconds with four
workers and peaks at 82 MiB per observed command. The first
draw census uses 2,520 compiled Game placements.

`reverse.py` coordinates the inverse layers,
`verify-grid.mjs` compares exact state sets, `audit.py`
checks the layer dependency chain and `first-draw.mjs` checks
the named starts. The delivery audit initially compared the
full seed receipt to its shorter input descriptor. It now
checks the descriptor fields and independently checks the
additional seed metadata. The corrected audit passes.
This is a finite checked computation over compiled Bend Game.
The backward recurrence's soundness argument is outside the
ordinary Bend proof corpus.

The maintained Bend sources and build gates are unchanged.
Focused checks passed. The full Bend suite, optional BendTT
and native/SQLite gates, and root Rust gates were skipped.


[LOW-BOUNDARY-RETURN.md](LOW-BOUNDARY-RETURN.md) expands the target
to the recorded height-two family and bounds its phase-two return.
