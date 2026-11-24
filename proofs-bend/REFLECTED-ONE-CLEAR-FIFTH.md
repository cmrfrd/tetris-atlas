# Verify the reflected fifth-bag handoff

Reflect the [one-clear fourth-bag fold](ONE-CLEAR-FIFTH.md) and
check every fifth-bag continuation. The two earlier S-first
opening repairs have a route to the reflected fold root.

## Verify all 509 destinations

Of the 509 reflected destinations, 45 already have checked
fifth-bag policies in the catalog. Reconstruct 443 policies
from their original checked tables in memory. The runner
applies the fixed board, piece and action reflection and
checks that applying it twice restores each row. Compiled
Bend accepts every reconstructed graph. Independent Game
replay checks all 5,040 orders and matches the exact
reflected endpoint list for each graph.

The four-worker batch takes 33.9 seconds and peaks at 156.7
MiB per worker. It retains 15.3 MiB of receipts for 167.0
MiB of transformed tables, with the original tables already
available. Fresh search supplies the other 21 policies.
All pass compiled Bend, strict pressure checking and Game
replay.

Compiled Bend accepts the reflected fourth-bag fold against
all 509 destinations. Both the removed-leaf and incorrect
terminal-bag controls reject. The reflected start is
`00000101010107070303`.

## Compose both routes and recheck closure

The [two S-first repairs](PHASE-SIX-EXPANSION.md) reach the
original phase-six source after 1,440 two-bag prefixes on the
selected T-first branch of bag two. Replay the original
third-bag policy. Exactly 37 third-bag orders per prefix
reach the reflected fold. All fourth- and fifth-bag orders
are checked after those **53,280 three-bag prefixes**.

The four selected first-bag orders across the two routes cover
**2,706,794,496,000 five-bag sequences** on their designated
branches. Each orientation contributes the same number.

The sharded catalog has 15,838 options at 14,765 starts.
Only the reflected fold root enters the first round. The
rounds retain 57, seven and zero, with the second-round
set unchanged. Checking 23,452,903 endpoint edges takes
25.3 seconds at 24.9 MiB peak RSS. All 57 first-round
survivors are within the earlier 87-board avoidance target.

At source revision `97b137e1`, the delivery receipt under
`artifacts/reflected-one-clear-fifth/` has SHA-256
`dc1b74b200c6bc27fcc6912849392e5cf2cde4f5b65c880ba0eac76b244825d9`.
Focused replay, Atlas and rank checks passed. Full Bend,
optional kernel and Rust suites were skipped for the
documentation-only change. Guaranteed entry and infinite
play remain open.
